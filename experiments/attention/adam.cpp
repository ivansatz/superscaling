// AdamW on all 681 parameters of the original 2 -> 8 single-query network.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
extern "C" double attention(const double*,const double*,const double*,int,double*,double*);
namespace {
constexpr int J=64,D=8,P=681,B=128;
constexpr int POS=0,Q=512,E=520,EB=536,K=544,V=608,R=672,BIAS=680;
struct Projection {
    std::array<double,D> score{},value{};
    std::array<double,133> coeff{};
    explicit Projection(const double* p) {
        for(int k=0;k<D;k++)for(int i=0;i<D;i++){
            score[k]+=p[Q+i]*p[K+i*D+k]/std::sqrt(8.);
            value[k]+=p[R+i]*p[V+i*D+k];
        }
        for(int k=0;k<D;k++){
            for(int r=0;r<2;r++){
                coeff[r]+=score[k]*p[E+2*k+r];
                coeff[2+r]+=value[k]*p[E+2*k+r];
            }
            for(int j=0;j<J;j++){
                const double h=p[POS+j*D+k]+p[EB+k];
                coeff[4+j]+=score[k]*h;
                coeff[4+J+j]+=value[k]*h;
            }
        }
        coeff[132]=p[BIAS];
    }
    void backward(const double *p,const double *g,double *grad)const{
        std::fill(grad,grad+P,0.);
        for(int k=0;k<D;k++){
            double gs=0.,gv=0.;
            for(int r=0;r<2;r++){
                gs+=g[r]*p[E+2*k+r];gv+=g[2+r]*p[E+2*k+r];
                grad[E+2*k+r]=score[k]*g[r]+value[k]*g[2+r];
            }
            for(int j=0;j<J;j++){
                const double h=p[POS+j*D+k]+p[EB+k];
                gs+=h*g[4+j];gv+=h*g[4+J+j];
                const double gh=score[k]*g[4+j]+value[k]*g[4+J+j];
                grad[POS+j*D+k]=gh;grad[EB+k]+=gh;
            }
            for(int i=0;i<D;i++){
                grad[Q+i]+=gs*p[K+i*D+k]/std::sqrt(8.);
                grad[K+i*D+k]=gs*p[Q+i]/std::sqrt(8.);
                grad[R+i]+=gv*p[V+i*D+k];
                grad[V+i*D+k]=gv*p[R+i];
            }
        }
        grad[BIAS]=g[132];
    }
};
}
extern "C" double network_objective(const double*x,const double*y,int n,const double*p,double*grad){
    const Projection proj(p);double g[133];
    const double sse=attention(x,y,proj.coeff.data(),n,g,nullptr);
    proj.backward(p,g,grad);return sse;
}
extern "C" void network_coeff(const double *p,double *out){
    const Projection proj(p);std::copy(proj.coeff.begin(),proj.coeff.end(),out);
}
extern "C" void train_adam(const double*x,const double*y,double*p,const int*order,int steps,
    const int *ck,int count,double*snapshots,double lr,double wd){
    double g[P],m[P]={},v[P]={},by[B];
    std::vector<double> bx(B*J*2);
    int c=0;double b1pow=1.,b2pow=1.;
    for(int t=1;t<=steps;t++){
        for(int i=0;i<B;i++){
            const int id=order[(t-1)*B+i];
            std::copy_n(x+id*2*J,2*J,bx.data()+i*2*J);by[i]=y[id];
        }
        network_objective(bx.data(),by,B,p,g);
        b1pow*=.9;b2pow*=.999;
        const double mscale=lr/(1.-b1pow),vscale=1./std::sqrt(1.-b2pow);
        for(int k=0;k<P;k++){
            const double a=g[k]/B;
            m[k]=.9*m[k]+.1*a;v[k]=.999*v[k]+.001*a*a;
            p[k]=(1.-lr*wd)*p[k]-mscale*m[k]/(vscale*std::sqrt(v[k])+1e-8);
        }
        if(c<count && t==ck[c]){
            std::copy_n(p,P,snapshots+c*P);c++;
        }
    }
}
extern "C" void train_adam_averaged(const double*x,const double*y,double*p,const int*order,int steps,
    const int *ck,int count,double*snapshots,double*averaged,double lr,double wd){
    double g[P],m[P]={},v[P]={},by[B];
    std::vector<double> bx(B*J*2);
    int c=0;double b1pow=1.,b2pow=1.;
    std::array<double,P> ema{};
    std::copy_n(p,P,ema.begin());
    for(int t=1;t<=steps;t++){
        for(int i=0;i<B;i++){
            const int id=order[(t-1)*B+i];
            std::copy_n(x+id*2*J,2*J,bx.data()+i*2*J);by[i]=y[id];
        }
        network_objective(bx.data(),by,B,p,g);
        b1pow*=.9;b2pow*=.999;
        const double mscale=lr/(1.-b1pow),vscale=1./std::sqrt(1.-b2pow);
        for(int k=0;k<P;k++){
            const double a=g[k]/B;
            m[k]=.9*m[k]+.1*a;v[k]=.999*v[k]+.001*a*a;
            p[k]=(1.-lr*wd)*p[k]-mscale*m[k]/(vscale*std::sqrt(v[k])+1e-8);
        }
        if(t%16==0){
            const double tau=std::min(1024.,t/8.);
            const double rate=-std::expm1(-16./tau);
            for(int k=0;k<P;k++) ema[k]+=rate*(p[k]-ema[k]);
        }
        if(c<count && t==ck[c]){
            std::copy_n(ema.begin(),P,averaged+c*P);
            std::copy_n(p,P,snapshots+c*P);c++;
        }
    }
}
