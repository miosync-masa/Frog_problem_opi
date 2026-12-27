#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
// Central differences in the chest frame, mass-proportional damping, 3 Hz.
extern "C" double run(int N,int E,int B,int steps,int cycles,double amp,int*tri,int*arc,double*q,double*grad,double*mu,double*A,double*len,double*mass,double*out,double*taut,int*contacts,double phase,double width){
 double pi=acos(-1.),om=6*pi,dt=1./(3*steps),c=.1*om,h=c*dt/2,mind=1;
 vector<double>x(q,q+2*N),old=x,F(2*N);
 vector<int> base;vector<double> weight;
 for(int i=0;i<N;i++)if(width>0&&q[2*i+1]<1e-9&&q[2*i]<-.070+width){
   double r=(q[2*i]+.070)/width; base.push_back(2*i);weight.push_back(.5+.5*cos(pi*r));}
 for(int k=0;k<steps*cycles;k++){
  double z=double(k)/steps,acc=9.81+amp*om*om*cos(2*pi*z)*(z<3?.5-.5*cos(pi*z/3):1);
  double offset=amp*(cos(2*pi*z-phase)-cos(2*pi*z))*(z<3?.5-.5*cos(pi*z/3):1);
  for(unsigned j=0;j<base.size();j++)x[base[j]]=q[base[j]]+offset*weight[j];
  for(int j=0;j<N;j++){F[2*j]=mass[j]*acc;F[2*j+1]=0;}
  for(int i=0;i<E;i++){
   double a=0,b=0,c1=0,d=0;double*G=grad+i*6;
   for(int j=0;j<3;j++){
    int r=2*tri[3*i+j];a+=x[r]*G[2*j];b+=x[r]*G[2*j+1];c1+=x[r+1]*G[2*j];d+=x[r+1]*G[2*j+1];
   }
   double J=a*d-b*c1;if(!(J>0))return -1;mind=min(mind,J);
   double m=mu[i]*A[i],p=(18000*(J-1)-mu[i]/J)*A[i];
   double ax=m*a+p*d,bx=m*b-p*c1,ay=m*c1-p*b,by=m*d+p*a;
   for(int j=0;j<3;j++){int r=2*tri[3*i+j];F[r]-=ax*G[2*j]+bx*G[2*j+1];F[r+1]-=ay*G[2*j]+by*G[2*j+1];}
  }
  int t=k-steps*(cycles-2);
  for(int i=0;i<B;i++){
   int r=2*arc[i],s=2*arc[i+1];double a=x[s]-x[r]+((width==0 && i==B-1)?offset:0.),b=x[s+1]-x[r+1],l=sqrt(a*a+b*b);
   double f=max(0.,100*(1/len[i]-1/l));
   if(t>=0)taut[t*B+i]=f*l;
   F[r]+=f*a;F[s]-=f*a;F[r+1]+=f*b;F[s+1]-=f*b;
  }
  if(t>=0&&t%(steps/100)==0)copy(x.begin(),x.end(),out+(t/(steps/100))*2*N);
  for(int i=0;i<2*N;i++)if(q[2*(i/2)+1]>1e-9){
    double tmp=x[i]; x[i]+=((1-h)*(x[i]-old[i])+dt*dt*F[i]/mass[i/2])/(1+h);old[i]=tmp;
    if(i%2&&x[i]<0){x[i]=0;(*contacts)++;}
  }
 }
 return mind;
}
