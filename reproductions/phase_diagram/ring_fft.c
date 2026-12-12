/* Double precision FFTW implementation of omega_simulate.m (simultaneous Euler).
   Each input row is an independent condition. The output stores three little-endian
   float64 values every ten updates: wrapped relative position, peak rate, total rate.
   Compile with cc -O3 ring_fft.c -lfftw3 -lm -o ring_fft on a little-endian host. */
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 512, STRIDE = 10, LUT = 131072 };
static const double dt = .3, width = .4;
static double u[N], slow[N], rate[N], rec[N], x[N], cosine[N], sine[N];
static double weight[N/2+1], envelope[LUT+1];
static fftw_complex spectrum[N/2+1];

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *jobs = fopen(argv[1], "r");
    if (!jobs) return 2;
    fftw_plan forward = fftw_plan_dft_r2c_1d(N, rate, spectrum, FFTW_ESTIMATE);
    fftw_plan inverse = fftw_plan_dft_c2r_1d(N, spectrum, rec, FFTW_ESTIMATE);
    for (int j=0; j<N; j++) {
        x[j] = -M_PI + 2*M_PI*j/N;
        cosine[j] = cos(x[j]); sine[j] = sin(x[j]);
        double d = fmin(j,N-j)*2*M_PI/N;
        rate[j] = exp(-d*d/(2*width*width))/(5*sqrt(2*M_PI)*width);
    }
    fftw_execute(forward);
    for (int j=0; j<=N/2; j++) weight[j] = spectrum[j][0]/N;
    char name[256], tmp[270];
    double alpha, m, speed, input_width, duration;
    int sequential;
    while (fscanf(jobs,"%255s %lf %lf %lf %lf %lf %d",name,&alpha,&m,&speed,
                  &input_width,&duration,&sequential)==7) {
        snprintf(tmp,sizeof(tmp),"%s.partial",name);
        FILE *out = fopen(tmp,"wb");
        if (!out) return 3;
        memset(u,0,sizeof u); memset(slow,0,sizeof slow); memset(rate,0,sizeof rate);
        for (int j=0; j<=LUT; j++) {
            double d=M_PI*j/LUT;
            envelope[j]=alpha*exp(-d*d/(4*input_width*input_width));
        }
        double loc=-5*M_PI/8;
        for (int step=1; step<=lround(duration/dt); step++) {
            loc += speed*dt;
            if (loc>=M_PI) loc-=2*M_PI;
            fftw_execute(forward);
            for (int j=0; j<=N/2; j++) {
                spectrum[j][0]*=weight[j]; spectrum[j][1]*=weight[j];
            }
            fftw_execute(inverse);
            double sum=0, peak=0;
            for (int j=0; j<N; j++) {
                double d=fabs(x[j]-loc);
                double z=fmin(d,2*M_PI-d)*(LUT/M_PI);
                int k=(int)fmin(z,LUT-1);
                double drive=envelope[k]+(z-k)*(envelope[k+1]-envelope[k]);
                double next=u[j]+dt/3*(-u[j]+rec[j]-slow[j]+drive);
                slow[j]+=dt/144*(m*(sequential ? next : u[j])-slow[j]);
                u[j]=fmax(0,next);
                rate[j]=u[j]*u[j]; sum+=rate[j]; peak=fmax(peak,rate[j]);
            }
            double scale=5/(1+5*sum);
            for (int j=0; j<N; j++) rate[j]*=scale;
            if (step % STRIDE == 0) {
                double c=0,s=0;
                for (int j=0; j<N; j++) { c+=cosine[j]*rate[j]; s+=sine[j]*rate[j]; }
                double record[]={remainder(atan2(s,c)-loc,2*M_PI),peak*scale,sum*scale};
                if (fwrite(record,sizeof(double),3,out)!=3) return 4;
            }
        }
        if (fclose(out) || rename(tmp,name)) return 4;
    }
    if (!feof(jobs)) return 5;
    fclose(jobs);
    fftw_destroy_plan(forward); fftw_destroy_plan(inverse);
    return 0;
}
