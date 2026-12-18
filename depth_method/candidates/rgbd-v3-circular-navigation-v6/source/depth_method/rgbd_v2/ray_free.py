"""Incremental measured free volumes, clipped to the actual body height bands.

Inverse projection batches the pixel rays instead of walking their centre lines
in Python. A positive rectangle predicate covers the *whole* queried volume;
the optional pixel-cell predicate removes rectangle overcoverage. Neither a
missing return nor a single traversing ray certifies a whole voxel. Only source
sequence IDs are retained here; age, pose budget and source identity are checked
again when producing the layer deadlines.
"""
from collections import OrderedDict
import weakref
from time import perf_counter
import numpy as np
from femto_dev.stage2_evidence import SparseRectangleProofCache
from rgbdnav.contracts import transform
from .body_model import BodyModel
from .tile_cover import box_vertices
from .proof_cache import VolumeProofCache


RATE = .12 * .01 + .4 * .001


class RayFreeSpace:
    def __init__(self, grid, settings):
        self.settings = settings
        self.origin = np.r_[grid.origin, grid.p['z_min_m']]
        self.resolution = grid.resolution
        self.shape = grid.occupied.shape[:2]
        self.body = BodyModel.from_config(grid.config)
        self.bands = []
        self.sources = OrderedDict()
        self.revision = 0
        self.attempts = self.positive = self.exact_positive = self.published = 0
        self.wall_s = 0.
        self._projection_key=None;self._projection=None
        self.proof_contract=VolumeProofCache.contract(grid)
        self.source_count = max(2, int(grid.dev['static_min_observations']))
        for box in self.body.boxes:
            low, high = self.body.z_bounds(box)
            edges = grid.p['z_min_m'] + np.arange(len(grid.z) + 1) * grid.z_resolution
            bounds = [(max(low, a), min(high, b)) for a, b in zip(edges, edges[1:])
                      if max(low, a) < min(high, b)]
            self.bands.append(dict(name=box.name, height=(low, high), bounds=bounds,
                witnesses=np.full((*self.shape, len(bounds), self.source_count), -1, np.int32),
                observed=np.zeros(self.shape, bool), checked=np.zeros(self.shape, bool), cursor=-1))
        self.nbytes = sum(b['witnesses'].nbytes + b['observed'].nbytes + b['checked'].nbytes for b in self.bands)
        if self.nbytes > settings['maximum_bytes']:
            raise ValueError('Ray-free layer storage exceeds its explicit capacity')
        # Per-frame filters never retain depth sources. Their payload has a
        # separate fixed bound, in addition to the witness-array capacity.
        self.filters = SparseRectangleProofCache(limit=settings['maximum_filter_images'])

    def _check_contract(self,grid):
        contract=VolumeProofCache.contract(grid)
        if contract!=self.proof_contract:
            for band in self.bands:band['witnesses'].fill(-1)
            self.sources.clear();self.proof_contract=contract;self.revision+=1
            self._projection_key=None;self._projection=None

    def _register(self, entry):
        timestamp, budget, sequence, matrix, depth = entry
        if depth.flags.writeable:
            return False
        if not 0 <= int(sequence) <= np.iinfo(np.int32).max:
            raise ValueError('Nonnegative int32 source sequence required')
        previous=self.sources.get(int(sequence))
        if (previous is None or previous[0]!=timestamp or previous[1]!=budget or
                previous[2]!=np.asarray(matrix).tobytes() or previous[3]() is not depth):
            # A reused sequence number must not rebind old volume proofs to a
            # replacement image or camera transform, including after eviction.
            for band in self.bands:
                band['witnesses'][band['witnesses']==sequence]=-1
        self.sources[int(sequence)] = (float(timestamp), float(budget), np.asarray(matrix).tobytes(), weakref.ref(depth))
        self.sources.move_to_end(int(sequence))
        return True

    def _write(self, band, columns, level, sequence):
        if not len(columns):
            return 0
        rows = band['witnesses'][columns[:, 0], columns[:, 1], level].copy()
        new = ~(rows == sequence).any(1)
        rows[new, 1:] = rows[new, :-1]
        rows[new, 0] = sequence
        band['witnesses'][columns[:, 0], columns[:, 1], level] = rows
        return int(new.sum())

    def integrate(self, grid, entry):
        began = perf_counter()
        self._check_contract(grid)
        if not self._register(entry):
            return
        timestamp, budget, sequence, camera_from_map, depth = entry
        alive = {int(s[2]) for s in grid.archive}
        self.sources = OrderedDict((s, value) for s, value in self.sources.items() if s in alive)
        self.filters.filters.clear()
        self.filters.safe_sequence = None
        radius = self.settings['local_radius_m']
        camera_origin = np.linalg.inv(camera_from_map)[:3, 3]
        lo = np.maximum(0, np.floor((camera_origin[:2] - radius - self.origin[:2]) / self.resolution).astype(int))
        hi = np.minimum(self.shape, np.ceil((camera_origin[:2] + radius - self.origin[:2]) / self.resolution).astype(int))
        if (hi <= lo).any():
            return
        xx, yy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing='ij')
        columns = np.column_stack((xx.ravel(), yy.ravel()))
        xy = self.origin[:2] + (columns + .5) * self.resolution
        k = np.asarray(grid.camera['K'])
        exact_left = self.settings['exact_pixel_fallback_volumes_per_frame']
        for band in self.bands:
            center = np.column_stack((xy, np.full(len(xy), np.mean(band['height']))))
            optical = transform(center, camera_from_map)
            uv = optical[:, :2] / np.maximum(optical[:, 2, None], 1e-12) * np.diag(k)[:2] + k[:2, 2] - grid.camera['pixel_center_offset']
            visible = ((optical[:, 2] >= grid.camera['depth_min_m']) &
                (optical[:, 2] <= grid.p['integration_max_depth_m']) &
                (uv >= 0).all(1) & (uv <= [depth.shape[1]-1, depth.shape[0]-1]).all(1) &
                (np.linalg.norm(xy-camera_origin[:2], axis=1) <= radius))
            candidates = columns[visible]
            if not len(candidates):
                continue
            band['observed'][tuple(candidates.T)] = True
            ids = np.ravel_multi_index(tuple(candidates.T), self.shape)
            first = np.searchsorted(ids, band['cursor'], side='right')
            order = np.r_[np.arange(first, len(ids)), np.arange(first)]
            chosen = order[:self.settings['columns_per_layer_per_frame']]
            selected = candidates[chosen]
            band['cursor'] = int(ids[chosen[-1]])
            xy_selected = self.origin[:2] + (selected + .5) * self.resolution
            for level, (z0, z1) in enumerate(band['bounds']):
                centers = np.column_stack((xy_selected, np.full(len(selected), (z0+z1)/2)))
                guard = 16*np.spacing(max(1., float(np.abs(centers).max())))
                good = self.filters.proof(centers, camera_from_map, depth, grid.camera, grid.p,
                    self.resolution+2*guard, z1-z0+2*guard, sequence)
                self.attempts += len(good)
                # Spend bounded exact work on the lowest slab first, where a
                # rectangle can overlap floor pixels outside the actual volume.
                if exact_left and level == 0:
                    from .pixel_volume import convex_volume_pixel_proof
                    rejected = np.flatnonzero(~good)
                    # Reject impossible candidates in one batch, so the bounded
                    # exact budget reaches useful floor-adjacent volumes.
                    possible=self._necessary_samples(centers[rejected],z1-z0,camera_from_map,depth,grid)
                    selected_exact=rejected[possible][:exact_left]
                    for index in selected_exact:
                        c = centers[index]
                        vertices = box_vertices(np.nextafter(c-[self.resolution/2, self.resolution/2, (z1-z0)/2]-guard, -np.inf),
                                                np.nextafter(c+[self.resolution/2, self.resolution/2, (z1-z0)/2]+guard, np.inf))
                        exact = convex_volume_pixel_proof(vertices, camera_from_map, depth, grid.camera, grid.p, True)
                        good[index] = exact
                        self.exact_positive += int(exact)
                    exact_left -= len(selected_exact)
                self.positive += int(good.sum())
                self._write(band, selected[good], level, int(sequence))
            band['checked'][tuple(selected.T)] = True
        self.revision += 1
        self.wall_s += perf_counter() - began

    def _necessary_samples(self,centers,z_size,matrix,depth,grid):
        """Only a negative filter; success always requires the full predicate."""
        if not len(centers):return np.empty(0,bool)
        offsets=np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5] for z in [-.5,.5]])
        points=centers[:,None,:]+offsets[None,:,:]*[self.resolution,self.resolution,z_size]
        optical=transform(points.reshape(-1,3),matrix).reshape(len(centers),8,3)
        z=optical[:,:,2];k=np.asarray(grid.camera['K'])
        uv=optical[:,:,:2]/np.maximum(z[:,:,None],1e-12)*np.diag(k)[:2]+k[:2,2]-grid.camera['pixel_center_offset']
        valid=(z>=grid.camera['depth_min_m']).all(1)&(z<=grid.p['integration_max_depth_m']).all(1)
        valid&=(uv>=0).all((1,2))&(uv<=[depth.shape[1]-1,depth.shape[0]-1]).all((1,2))
        indices=np.flatnonzero(valid)
        xy=np.rint(uv[indices]).astype(int);measured=depth[xy[:,:,1],xy[:,:,0]].astype(float)
        error=grid.p['depth_error_constant_m']+grid.p['depth_error_quadratic_m']*measured**2
        valid[indices]=(np.isfinite(measured)&(measured>=grid.camera['depth_min_m'])&
            (measured<=grid.camera['depth_max_m'])&(measured-error>z[indices])).all(1)
        return valid

    def _source_deadlines(self, grid):
        current = {int(s[2]): s for s in grid.archive}
        result = {}
        for sequence, (timestamp, budget, matrix, reference) in self.sources.items():
            entry = current.get(sequence)
            if (entry is None or reference() is not entry[4] or entry[4].flags.writeable or
                entry[0] != timestamp or entry[1] != budget or np.asarray(entry[3]).tobytes() != matrix or
                not 0 <= grid.time-timestamp <= grid.dev['static_memory_max_s'] or
                not -1e-12 <= grid.pose_budget-budget <= grid.dev['static_pose_budget_m']):
                continue
            pose_until = grid.time + (budget + grid.dev['static_pose_budget_m'] - grid.pose_budget) / RATE
            result[sequence] = (min(timestamp+grid.p['free_age_s'], pose_until),
                                min(timestamp+grid.dev['static_memory_max_s'], pose_until))
        return result

    def project(self, grid, body):
        self._check_contract(grid)
        if [body.z_bounds(b) for b in body.boxes] != [b['height'] for b in self.bands]:
            raise ValueError('Ray-free coverage cannot be reused for different height intervals')
        context=tuple((s[0],s[1],s[2],np.asarray(s[3]).tobytes(),id(s[4]),s[4].flags.writeable) for s in grid.archive)
        key=(grid.geometry_epoch,self.revision,grid.time,grid.pose_budget,grid.p['free_age_s'],
            grid.dev['static_memory_max_s'],grid.dev['static_pose_budget_m'],grid.dev['static_min_observations'],context)
        if key==self._projection_key:return self._projection
        eligible = self._source_deadlines(grid)
        projections = []
        for band in self.bands:
            witnesses = band['witnesses']
            recent = np.full(witnesses.shape, -np.inf)
            static = np.full(witnesses.shape, -np.inf)
            if eligible:
                sequences = np.array(sorted(eligible), np.int32)
                values = np.asarray([eligible[int(s)] for s in sequences])
                active = np.flatnonzero(witnesses.ravel() >= 0)
                found = np.searchsorted(sequences, witnesses.ravel()[active])
                valid = found < len(sequences)
                valid[valid] &= sequences[found[valid]] == witnesses.ravel()[active[valid]]
                recent.ravel()[active[valid]] = values[found[valid], 0]
                static.ravel()[active[valid]] = values[found[valid], 1]
            enough = (np.isfinite(static).sum(3) >= grid.dev['static_min_observations'])
            until = np.maximum(recent.max(3), np.where(enough, static.min(3), -np.inf)).min(2)
            projections.append(dict(free_until=until, pending=band['observed'] & ~band['checked'],
                height_m=np.array(band['height']), revision=self.revision))
        self._projection_key=key;self._projection=tuple(projections)
        return self._projection

    def publish(self, grid, vertices, proof):
        """Materialize only complete fixed cells contained in a proven AABB.

        Partial body/prior proofs never fill a whole map cell. Partition leaves
        can be published independently when their original witnesses exist.
        """
        if not proof.get('valid'):
            return
        self._check_contract(grid)
        for item in proof.get('tiles', ()):
            self.publish(grid, np.asarray(item['proof_vertices_m']), item['proof'])
        for item in proof.get('children', ()):
            self.publish(grid, np.asarray(item.get('proof_vertices_m', item.get('vertices_m', item.get('required_vertices_m')))), item['proof'])
        witnesses = proof.get('witnesses', ())
        if not witnesses:
            return
        vertices = np.asarray(proof.get('proof_vertices_m', vertices), float)
        low, high = vertices.min(0), vertices.max(0)
        # This publishing path accepts rectangular prisms only.
        if not np.all((vertices == low) | (vertices == high)):
            return
        if len(np.unique(vertices, axis=0)) != 8:
            return
        first = np.maximum(0, np.ceil((low[:2]-self.origin[:2])/self.resolution).astype(int))
        last = np.minimum(self.shape, np.floor((high[:2]-self.origin[:2])/self.resolution).astype(int))
        if (last <= first).any():
            return
        x, y = np.meshgrid(np.arange(first[0], last[0]), np.arange(first[1], last[1]), indexing='ij')
        columns = np.column_stack((x.ravel(), y.ravel()))
        # Recheck actual coordinates after integer rounding, without inward tolerances.
        a = self.origin[:2] + columns*self.resolution
        columns = columns[((a >= low[:2]).all(1)) & ((a+self.resolution <= high[:2]).all(1))]
        entries = {int(s[2]): s for s in grid.archive}
        inserted=0
        for witness in witnesses:
            entry = entries.get(int(witness['sequence']))
            if (entry is None or entry[0] != witness['time_s'] or entry[1] != witness['pose_budget_m'] or
                    not self._register(entry)):
                continue
            for band in self.bands:
                for level, (z0, z1) in enumerate(band['bounds']):
                    if z0 >= low[2] and z1 <= high[2]:
                        inserted+=self._write(band, columns, level, int(witness['sequence']))
                        self.published += len(columns)
        if inserted:self.revision += 1

    def stats(self):
        return dict(revision=self.revision, attempted_volumes=self.attempts,
            positive_source_volume_proofs=self.positive, exact_pixel_positive=self.exact_positive,
            published_source_volume_proofs=self.published, witness_array_bytes=self.nbytes,
            maximum_witness_array_bytes=self.settings['maximum_bytes'], retained_source_metadata=len(self.sources),
            elapsed_wall_s=self.wall_s, start_prior_written=False, ground_endpoint_rays_retained=True,
            full_voxel_written=False, full_height_intersections_required=True)
