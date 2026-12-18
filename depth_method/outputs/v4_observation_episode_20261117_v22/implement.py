from pathlib import Path
O=Path(__file__).resolve().parent;S=O.parents[2]/'depth_method/candidates/rgbd-v4-target-centered-v22/source/depth_method/rgbd_v4'
p=S/'view_refresh_track.py';s=p.read_text();start=s.index('            bounds=mask_bounds(mask)');end=s.index('        if not options:',start)
old=s[start:end];body=old[:old.index('            options.append')];method='    def _prepare_observation(self,mask,frame,pose):\n        h,w=frame.rgb.shape[:2];border=self.op[\'staging_view_border_fraction\']\n'+''.join(line[4:]+'\n' for line in body.splitlines())+'        return bounds,workarea_mask(mask,self.category)\n\n'
s=s[:start]+'''            bounds,working=self._prepare_observation(mask,frame,pose)
            options.append((score,bounds))
            if bounds['complete_view']:
                complete.append(dict(detection,mask=working))
'''+s[end:]
s=s.replace('    def update_native(self,frame,pose,detections,**kwargs):',method+'    def update_native(self,frame,pose,detections,**kwargs):');p.write_text(s)
p=S/'associated_surface.py';s=p.read_text();start=s.index('            yy,xx=np.nonzero(mask)');end=s.index('        accepted=measurement.update_native',start)
s=s[:start]+'''            bounds,working=self._prepare_observation(mask,frame,pose)
            if not bounds['complete_view']:continue
            selected.append(dict(detection,mask=working))
'''+s[end:];p.write_text(s)
