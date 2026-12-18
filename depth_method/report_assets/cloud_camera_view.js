// Presentation only. Use the source frame's base coordinates and RGB calibration,
// never a later SLAM pose or a mirrored bitmap, for a same-frame comparison.
let savedCloudMode=null;
function leaveCameraView(){
 $('cameraView').checked=false;$('cloudMode').disabled=false;
 if(savedCloudMode!==null){$('cloudMode').value=savedCloudMode;savedCloudMode=null;updateCloud()}
}
function projectRGBPoint(p,cam){
 const m=cam.optical_from_base;
 const q=m.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);
 if(q[2]<=.01)return null;
 // Coordinates are pixel centers on the displayed image, without a flip.
 return [cam.fx*q[0]/q[2]+cam.cx,cam.fy*q[1]/q[2]+cam.cy,q[2]];
}
window.__projectRGBPoint=projectRGBPoint;
function drawCameraCloud(ctx,w,h){
 stats.cameraView=true;
 if(!latestCloud){$('cloudStamp').textContent='截至当前尚无点云来源';return}
 const f=latestCloud,cam=data.clouds.rgb_camera_view,scale=Math.min(w/cam.width,h/cam.height);
 const ox=(w-cam.width*scale)/2,oy=(h-cam.height*scale)/2;
 if(!f.cameraImage){const im=new Image();f.cameraImage=im;im.onload=()=>{if(latestCloud===f&&$('cameraView').checked)drawCloud()};im.src=f.camera_rgb}
 const background=$('cameraBackground').checked;
 if(background&&f.cameraImage.complete&&f.cameraImage.naturalWidth){ctx.drawImage(f.cameraImage,ox,oy,cam.width*scale,cam.height*scale);ctx.fillStyle='#11242e33';ctx.fillRect(ox,oy,cam.width*scale,cam.height*scale)}
 ctx.strokeStyle='#78909f';ctx.strokeRect(ox,oy,cam.width*scale,cam.height*scale);
 const colored=$('heightColor').checked,highlight=$('obstaclePoints').checked;
 const points=unpack(f).map(p=>({p,v:projectRGBPoint(p,cam)})).filter(({v})=>v&&v[0]>=0&&v[0]<cam.width&&v[1]>=0&&v[1]<cam.height);
 points.sort((a,b)=>b.v[2]-a.v[2]);
 for(const {p,v}of points){
  ctx.fillStyle=highlight&&p[6]?(f.tracked===false?'#ffb36b':'#ff6868'):colored?'hsl('+Math.round(215-Math.max(0,Math.min(1.8,p[2]))*95)+' 70% 65%)':highlight?'#a3b4c077':`rgb(${p[3]},${p[4]},${p[5]})`;
  const dot=highlight&&p[6]?3.2:1.8;ctx.fillRect(ox+v[0]*scale-dot/2,oy+v[1]*scale-dot/2,dot,dot);
 }
 stats.drawnPoints=points.length;stats.obstaclePoints=points.filter(x=>x.p[6]).length;stats.backgroundPoints=points.length-stats.obstaclePoints;stats.highlightObstacles=highlight;
 stats.cameraSource=f.sequence;stats.cameraImageLoaded=Boolean(f.cameraImage.complete&&f.cameraImage.naturalWidth);
 ctx.fillStyle='#11242edd';ctx.fillRect(ox+6,oy+6,Math.min(440,w-12),26);ctx.fillStyle='#d8e9f0';ctx.font='12px system-ui';ctx.fillText('同帧 RGB + 深度终点 · 图像左即相机左 · #'+f.sequence,ox+12,oy+24);
 $('cloudStamp').textContent='RGB与点云同源 #'+f.sequence+' / '+f.time_s.toFixed(1)+' s · 按原RGB相机内外参透视显示 · 可见障碍 '+stats.obstaclePoints.toLocaleString()+' 点 · 区间外背景 '+stats.backgroundPoints.toLocaleString()+' 点 · 仅当前单帧（深度视野大于RGB，画外点不显示）';
}
$('cameraView').onchange=()=>{
 if($('cameraView').checked){savedCloudMode=$('cloudMode').value;$('cloudMode').value='current';$('cloudMode').disabled=true;updateCloud()}
 else leaveCameraView();
 drawCloud();
};
$('cameraBackground').onchange=()=>drawCloud();
