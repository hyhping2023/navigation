/* Same all-pixel Z clip followed by positive-length XY row intersections as
 * ray_cuboid.project. No subsampling, interpolation, or endpoint inflation. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static void raster(double ax, double ay, double bx, double by,
                   double ox, double oy, double resolution, int size,
                   uint8_t *free_cells, int *covered_low, int *covered_high) {
    double start[2]={ax,ay}, end[2]={bx,by}, origin[2]={ox,oy};
    double enter=0., leave=1.;
    for (int k=0;k<2;k++) {
        double delta=end[k]-start[k], upper=origin[k]+resolution*size;
        if (delta==0.) { if (start[k]<origin[k] || start[k]>upper) return; }
        else {
            double a=(origin[k]-start[k])/delta, b=(upper-start[k])/delta;
            enter=fmax(enter,fmin(a,b)); leave=fmin(leave,fmax(a,b));
        }
    }
    if (!(leave>enter)) return;
    double sx=start[0]+(end[0]-start[0])*enter;
    double sy=start[1]+(end[1]-start[1])*enter;
    double ex=start[0]+(end[0]-start[0])*leave;
    double ey=start[1]+(end[1]-start[1])*leave;
    sx=(sx-ox)/resolution; sy=(sy-oy)/resolution;
    ex=(ex-ox)/resolution; ey=(ey-oy)/resolution;
    double dx=ex-sx, dy=ey-sy, xmin=fmin(sx,ex), xmax=fmax(sx,ex);
    int first=(int)floor(xmin), last=(int)(xmax>xmin?ceil(xmax)-1:floor(xmax));
    if (first<0) first=0; if (last>=size) last=size-1;
    for (int x=first;x<=last;x++) {
        double a=dx==0.?0.:(x-sx)/dx, b=dx==0.?1.:(x+1-sx)/dx;
        double low=fmax(0.,fmin(a,b)), high=fmin(1.,fmax(a,b));
        if (!(high>low)) continue;
        double y0=sy+dy*low, y1=sy+dy*high, ymin=fmin(y0,y1), ymax=fmax(y0,y1);
        int begin=(int)floor(ymin), finish=(int)(ymax>ymin?ceil(ymax)-1:floor(ymax));
        if (begin<0) begin=0; if (finish>=size) finish=size-1;
        if (finish<begin) continue;
        if (covered_low) {
            int low=covered_low[x],high=covered_high[x];
            if (begin>=low && finish<=high) continue;
            if (begin<=high+1 && finish>=low-1) {
                for (int y=begin;y<low && y<=finish;y++) free_cells[(size_t)x*size+y]=1;
                for (int y=high+1>begin?high+1:begin;y<=finish;y++) free_cells[(size_t)x*size+y]=1;
                covered_low[x]=begin<low?begin:low;covered_high[x]=finish>high?finish:high;
                continue;
            }
            if (finish-begin>high-low) {covered_low[x]=begin;covered_high[x]=finish;}
        }
        for (int y=begin;y<=finish;y++) free_cells[(size_t)x*size+y]=1;
    }
}

size_t depth_project(const double *depth, int height, int width,
                     double fx, double fy, double cx, double cy, double offset,
                     double minimum_depth, double maximum_depth, const double *m,
                     double lower_z, double upper_z, double ox, double oy,
                     double resolution, int size, uint8_t *free_cells,
                     uint8_t *hits, float *hit_z) {
    size_t count=0;
    int *bounds=malloc(2*(size_t)size*sizeof(int));
    int *covered_low=bounds,*covered_high=bounds?bounds+size:NULL;
    if (bounds) for (int x=0;x<size;x++) {covered_low[x]=size;covered_high[x]=-1;}
    double sx=m[3],sy=m[7],sz=m[11];
    for (int v=0;v<height;v++) for (int u=0;u<width;u++) {
        double d=depth[(size_t)v*width+u];
        if (!isfinite(d) || d<minimum_depth || d>maximum_depth) continue;
        double x=(u+offset-cx)*d/fx, y=(v+offset-cy)*d/fy;
        double px=((x*m[0]+y*m[1])+d*m[2])+sx;
        double py=((x*m[4]+y*m[5])+d*m[6])+sy;
        double pz=((x*m[8]+y*m[9])+d*m[10])+sz;
        if (pz>=lower_z && pz<=upper_z) {
            int ix=(int)floor((px-ox)/resolution), iy=(int)floor((py-oy)/resolution);
            if (ix>=0 && ix<size && iy>=0 && iy<size) {
                size_t id=(size_t)ix*size+iy; hits[id]=1; hit_z[id]=(float)pz; count++;
            }
        }
        double dz=pz-sz, enter=0.,leave=1.;
        if (dz==0.) {if (sz<lower_z || sz>upper_z) continue;}
        else {
            double a=(lower_z-sz)/dz,b=(upper_z-sz)/dz;
            enter=fmax(0.,fmin(a,b));leave=fmin(1.,fmax(a,b));
        }
        if (!(leave>enter)) continue;
        /* Preserve the original two sequential clips and their rounding. */
        raster(sx+(px-sx)*enter,sy+(py-sy)*enter,
               sx+(px-sx)*leave,sy+(py-sy)*leave,
               ox,oy,resolution,size,free_cells,covered_low,covered_high);
    }
    free(bounds);return count;
}
