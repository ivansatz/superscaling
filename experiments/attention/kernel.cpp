#include <cmath>
#include <algorithm>
#include <vector>
// For each sequence, project every 2D block to one score and one scalar value.
extern "C" double attention(const double *x,const double *y,const double *p,int n,
                            double *g,double *out) {
    constexpr int J=64, P=133;
    if(g) std::fill(g,g+P,0.);
    double loss=0.,a[J],v[J],z[J];
    for(int i=0;i<n;i++){
        const double *row=x+2*J*i;
        double maxz=-1e300;
        for(int j=0;j<J;j++){
            z[j]=p[0]*row[2*j]+p[1]*row[2*j+1]+p[4+j];
            v[j]=p[2]*row[2*j]+p[3]*row[2*j+1]+p[4+J+j];
            maxz=std::max(maxz,z[j]);
        }
        double norm=0.,pooled=0.;
        for(int j=0;j<J;j++){a[j]=std::exp(z[j]-maxz);norm+=a[j];pooled+=a[j]*v[j];}
        pooled/=norm;
        const double pred=pooled+p[P-1];
        if(out)out[i]=pred;
        if(!y)continue;
        const double diff=pred-y[i];loss+=diff*diff;
        if(!g)continue;
        const double scale=2.*diff/norm;
        g[P-1]+=2.*diff;
        for(int j=0;j<J;j++){
            const double value_grad=scale*a[j],score_grad=value_grad*(v[j]-pooled);
            g[0]+=score_grad*row[2*j];g[1]+=score_grad*row[2*j+1];
            g[2]+=value_grad*row[2*j];g[3]+=value_grad*row[2*j+1];
            g[4+j]+=score_grad;g[4+J+j]+=value_grad;
        }
    }
    return loss;
}
