/* Positive-length row/segment intersections. Cells use half-open ownership.
 * Identical geometry to ray_cuboid.raster_segments, without Python/NumPy
 * per-row temporary arrays. Input segments are already clipped to the map. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void ray_raster(const double *a, const double *b, size_t count,
                double ox, double oy, double resolution, int size,
                uint8_t *mask) {
    for (size_t n=0; n<count; ++n) {
        double ax=(a[2*n]-ox)/resolution, ay=(a[2*n+1]-oy)/resolution;
        double bx=(b[2*n]-ox)/resolution, by=(b[2*n+1]-oy)/resolution;
        double dx=bx-ax, dy=by-ay;
        double xmin=fmin(ax,bx), xmax=fmax(ax,bx);
        int first=(int)floor(xmin);
        int last=(int)(xmax>xmin ? ceil(xmax)-1 : floor(xmax));
        if (first<0) first=0;
        if (last>=size) last=size-1;
        for (int x=first; x<=last; ++x) {
            double t0=dx==0 ? 0 : (x-ax)/dx;
            double t1=dx==0 ? 1 : (x+1-ax)/dx;
            double lo=fmax(0,fmin(t0,t1)), hi=fmin(1,fmax(t0,t1));
            if (!(hi>lo)) continue;
            double y0=ay+dy*lo, y1=ay+dy*hi;
            double ymin=fmin(y0,y1), ymax=fmax(y0,y1);
            int begin=(int)floor(ymin);
            int finish=(int)(ymax>ymin ? ceil(ymax)-1 : floor(ymax));
            if (begin<0) begin=0;
            if (finish>=size) finish=size-1;
            for (int y=begin; y<=finish; ++y) mask[(size_t)x*size+y]=1;
        }
    }
}
