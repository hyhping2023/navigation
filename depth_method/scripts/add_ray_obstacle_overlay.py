"""Add exact pre-quantization height membership to the archived HTML review.

Presentation only: keep all original coordinates, videos, semantics, maps and
scores. Re-read sampled raw depth solely to label displayed measured endpoints.
"""
import argparse,base64,gzip,hashlib,json,re,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'depth_method'))
from rgbdnav.contracts import base_from_optical,transform


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())


def label_cloud(data,folder=None):
    folder=Path(folder) if folder is not None else Path(data['summary']['ray_replay']['source_case'])
    config=read(folder/'derived_config.json');cam=config['camera'];stride=data['clouds']['stride_px']
    bounds=np.asarray(config['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'])[:,2]
    template_path=folder/'source_snapshot/depth_method'/config['development']['self_depth_template']
    own_template=np.load(template_path)
    vv,uu=np.mgrid[0:cam['height']:stride,0:cam['width']:stride];vv=vv.ravel();uu=uu.ravel()
    circle=((uu+.5-cam['width']/2)**2+(vv+.5-cam['height']/2)**2)<=(cam['width']/2)**2
    vv,uu=vv[circle],uu[circle];k=np.asarray(cam['K']);offset=cam['pixel_center_offset']
    rays=np.column_stack(((uu+offset-k[0,2])/k[0,0],(vv+offset-k[1,2])/k[1,1],np.ones(len(vv))))
    extrinsic=base_from_optical(cam);checks=[]
    for frame in data['clouds']['frames']:
        dp=folder/'depth_f32'/f"{frame['sequence']:06d}.npy";depth=np.load(dp);z=depth[vv,uu]
        own=np.isfinite(own_template[vv,uu])&np.isfinite(z)&(abs(z-own_template[vv,uu])<=config['development']['self_depth_match_tolerance_m'])
        valid=np.isfinite(z)&(z>=cam['depth_min_m'])&(z<=min(cam['depth_max_m'],config['mapping']['integration_max_depth_m']))&~own
        points=transform(rays[valid]*z[valid,None],extrinsic)
        packed=np.frombuffer(base64.b64decode(frame['data']),np.uint8).reshape(-1,9)
        expected=np.rint(points*1000).astype('<i2').view(np.uint8).reshape(-1,6)
        assert len(points)==frame['count'] and np.array_equal(packed[:,:6],expected),'Displayed point/source ordering differs'
        mask=(points[:,2]>=bounds[0])&(points[:,2]<=bounds[1])
        frame['obstacle_membership']=base64.b64encode(np.packbits(mask,bitorder='little').tobytes()).decode()
        frame['obstacle_count']=int(mask.sum())
        quantized_z=np.rint(points[:,2]*1000)/1000
        rounded_mask=(quantized_z>=bounds[0])&(quantized_z<=bounds[1])
        checks.append(dict(sequence=frame['sequence'],points=len(points),in_band=int(mask.sum()),
            raw_depth_sha256=sha(dp),display_coordinates_identical=True,
            boundary_rounding_labels_corrected=int((mask!=rounded_mask).sum())))
    data['clouds']['obstacle_height_bounds_m']=bounds.tolist()
    data['clouds']['obstacle_label_source']='original_unquantized_valid_depth_endpoints_before_display_rounding'
    return dict(case=data['summary']['case'],height_bounds_m=bounds.tolist(),frames=checks,
        points=sum(x['points'] for x in checks),in_band=sum(x['in_band'] for x in checks),
        boundary_rounding_labels_corrected=sum(x['boundary_rounding_labels_corrected'] for x in checks),
        source_config_sha256=sha(folder/'derived_config.json'),self_template_sha256=sha(template_path))


def enhance(source):
    # Modify the self-contained review, without touching its archived source.
    replacements={
        '<option value="history">累计点云</option>':'<option value="history">累计全部点（障碍高亮）</option>',
        '<option value="current">当前观测点云</option>':'<option value="current">当前观测（障碍高亮）</option>',
        '<option value="slices">仅显示41.321～1035 mm范围内的实测点</option>':'<option value="slices" selected>只看区间内障碍点</option>',
        '<label><input id="heightColor" type="checkbox">按高度着色</label>':'<label><input id="obstaclePoints" type="checkbox" checked>障碍终点标红</label><label><input id="heightColor" type="checkbox">其余点按高度着色</label>',
        '<p id="cloudStamp"></p>':'<p id="cloudStamp"></p><p class="legend"><span><i class="dot red"></i>红点：41.321～1035 mm内的实测障碍终点</span><span><i class="dot gray"></i>灰点：区间外，仅作背景</span></p>',
        "v=new DataView(b.buffer,b.byteOffset,b.byteLength),p=[];":"v=new DataView(b.buffer,b.byteOffset,b.byteLength),flags=decode64(f.obstacle_membership),p=[];",
        'b[j+6],b[j+7],b[j+8]])':'b[j+6],b[j+7],b[j+8],Boolean(flags[i>>3]&(1<<(i&7)))])',
        'for(const p of unpack(f)){const x=':"for(const p of unpack(f)){if(mode==='slices'&&!p[6])continue;const x=",
        "Math.floor(z/.04);if(seen.has(k))":"Math.floor(z/.04)+','+Number(p[6]);if(seen.has(k))",
        'selected.push([x,y,z,p[3],p[4],p[5]])':'selected.push([x,y,z,p[3],p[4],p[5],p[6]])',
        "colored=$('heightColor').checked;let visible=":"colored=$('heightColor').checked,highlight=$('obstaclePoints').checked;let visible=",
        'world.filter(p=>!slices||(p[2]>=.04132135957479477&&p[2]<=1.035))':'world.filter(p=>!slices||p[6])',
        "ctx.fillStyle=colored?'hsl('":"ctx.fillStyle=highlight&&p[6]?(localOnly?'#ffb36b':'#ff6868'):colored?'hsl('",
        ":`rgb(${p[3]},${p[4]},${p[5]})`;ctx.fillRect(v[0],v[1],2.2,2.2)":":highlight?'#71859366':`rgb(${p[3]},${p[4]},${p[5]})`;const dot=highlight&&p[6]?3.2:1.8;ctx.fillRect(v[0]-dot/2,v[1]-dot/2,dot,dot)",
        "stats.drawnPoints=visible.length;":"stats.drawnPoints=visible.length;stats.obstaclePoints=visible.filter(x=>x.p[6]).length;stats.backgroundPoints=visible.length-stats.obstaclePoints;stats.highlightObstacles=highlight;",
        "ctx.fillStyle=end[2]>=.04132135957479477&&end[2]<=1.035?'#ff6868':'#97a3ad';":"ctx.fillStyle=p[6]?'#ff6868':'#97a3ad';",
        "+' 点 · SLAM 修订 '+":"+' 点 · 区间内障碍 '+stats.obstaclePoints.toLocaleString()+' 点 · 区间外背景 '+stats.backgroundPoints.toLocaleString()+' 点 · SLAM 修订 '+",
        "['cloudMode','planes','planeMap','rays','heightColor']":"['cloudMode','planes','planeMap','rays','heightColor','obstaclePoints']",
        '点云显示抽样不影响全像素规划。':'区间内所有显示的障碍终点可独立标红，不依赖射线开关。高度标签在原始坐标上计算，未使用显示坐标的毫米取整判断。点云仍为抽样展示，不改变全像素规划。',
        '仅显示机体坐标下的原始单帧点云，未融合地图。 ':'仅显示机体坐标下的原始单帧点云；橙色为区间内候选终点，未融合地图。 ',
    }
    for before,after in replacements.items():
        if before not in source:raise ValueError('Report format changed: '+before[:100])
        source=source.replace(before,after)
    return source


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert a.source.resolve()!=a.output.resolve()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise FileExistsError('New presentation artifact required')
    source=a.source.read_text();checks=[]
    pattern=r'(<script type="application/octet-stream" id="payload-\d+">)(.*?)(</script>)'
    def payload(match):
        data=json.loads(gzip.decompress(base64.b64decode(match[2])));checks.append(label_cloud(data))
        packed=gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        return match[1]+base64.b64encode(packed).decode()+match[3]
    out=enhance(re.sub(pattern,payload,source,flags=re.S));assert len(checks)==2
    a.output.write_text(out)
    receipt=dict(scope='presentation_only_obstacle_endpoint_highlight',source=str(a.source.resolve()),source_sha256=sha(a.source),
        output=str(a.output.resolve()),output_sha256=sha(a.output),source_script_sha256=sha(Path(__file__)),cases=checks,
        new_native_runs=0,new_model_calls=0,map_labels_changed=False,display_sampling_unchanged=True,
        label_before_coordinate_quantization=True)
    a.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output),cases=[{k:v for k,v in x.items() if k!='frames'} for x in checks]),ensure_ascii=False))

if __name__=='__main__':main()
