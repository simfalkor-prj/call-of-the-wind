'use strict';
/* Call of the Wind: base grafica (WebGL2), shader e caricamento */
const $=i=>document.getElementById(i),{sin,cos,abs,min,max,sqrt,PI,floor,exp,atan2,hypot,round}=Math;
const clamp=(x,a=0,b=1)=>x<a?a:x>b?b:x,mix=(a,b,t)=>a+(b-a)*t,sstep=(a,b,x)=>{x=clamp((x-a)/(b-a));return x*x*(3-2*x)};
const fail=t=>{$('load').hidden=false;$('load').classList.remove('off');$('lmsg').hidden=false;$('tap').hidden=true;$('lmsg').textContent=t;$('bar').hidden=true};
const cv=$('gl'),gl=cv.getContext('webgl2',{antialias:false,alpha:false,depth:false,powerPreference:'high-performance'});
if(!gl){fail('Questo browser non supporta WebGL 2, che serve per la grafica 3D.');throw Error('webgl2')}
const HDR=!!(gl.getExtension('EXT_color_buffer_float')||gl.getExtension('EXT_color_buffer_half_float'));gl.getExtension('OES_texture_float_linear');const ANI=gl.getExtension('EXT_texture_filter_anisotropic');
/* ---------- vettori e matrici ---------- */
const add=(a,b,s=1)=>[a[0]+b[0]*s,a[1]+b[1]*s,a[2]+b[2]*s],sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],mul=(a,s)=>[a[0]*s,a[1]*s,a[2]*s];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],len=a=>hypot(a[0],a[1],a[2]),norm=a=>mul(a,1/(len(a)||1)),mix3=(a,b,t)=>[mix(a[0],b[0],t),mix(a[1],b[1],t),mix(a[2],b[2],t)];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const basis=(r,u,b,p)=>[...r,0,...u,0,...b,0,...p,1];
const mm=(a,b)=>{const o=new Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o};
const mp=(m,p)=>[m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12],m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13],m[2]*p[0]+m[6]*p[1]+m[10]*p[2]+m[14]];
const md=(m,p)=>[m[0]*p[0]+m[4]*p[1]+m[8]*p[2],m[1]*p[0]+m[5]*p[1]+m[9]*p[2],m[2]*p[0]+m[6]*p[1]+m[10]*p[2]];
const inv=m=>{const p=[m[12],m[13],m[14]],r=m.slice(0,3),u=m.slice(4,7),b=m.slice(8,11);return[r[0],u[0],b[0],0,r[1],u[1],b[1],0,r[2],u[2],b[2],0,-dot(r,p),-dot(u,p),-dot(b,p),1]};
const persp=(fy,as,n,f)=>{const t=1/Math.tan(fy/2);return[t/as,0,0,0,0,t,0,0,0,0,(f+n)/(n-f),-1,0,0,2*f*n/(n-f),0]};
const ortho=(r,n,f)=>[1/r,0,0,0,0,1/r,0,0,0,0,-2/(f-n),0,0,0,-(f+n)/(f-n),1];
const I4=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],T=(x,y,z)=>[1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1],SCL=(x,y,z)=>[x,0,0,0,0,y,0,0,0,0,z,0,0,0,0,1];
const RX=a=>[1,0,0,0,0,cos(a),sin(a),0,0,-sin(a),cos(a),0,0,0,0,1],RY=a=>[cos(a),0,-sin(a),0,0,1,0,0,sin(a),0,cos(a),0,0,0,0,1],RZ=a=>[cos(a),sin(a),0,0,-sin(a),cos(a),0,0,0,0,1,0,0,0,0,1];
const lookAt=(e,t,up=[0,1,0])=>{const b=norm(sub(e,t)),r=norm(cross(up,b));return basis(r,cross(b,r),b,e)};
const frameOf=d=>{const z=norm(d),x=norm(cross(abs(z[1])>.9?[1,0,0]:[0,1,0],z));return[x,cross(z,x),z]};
/* ---------- casuale e rumore ---------- */
let seed=7;const rnd=()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const LT=new Float32Array(65536).map(()=>rnd());
const vn=(x,y)=>{const xi=floor(x),yi=floor(y);let u=x-xi,v=y-yi;u=u*u*(3-2*u);v=v*v*(3-2*v);const a=xi&255,b=xi+1&255,c=(yi&255)<<8,d=(yi+1&255)<<8;return(LT[a+c]*(1-u)+LT[b+c]*u)*(1-v)+(LT[a+d]*(1-u)+LT[b+d]*u)*v};
const fbm=(x,y,o)=>{let s=0,a=.5,n=0;while(o--){s+=a*vn(x,y);n+=a;a*=.5;x=x*2.03+17.3;y=y*2.03+9.1}return s/n};
/* ---------- shader ---------- */
const N=2048;let CS=2.5,HALF=2560;let SUN=norm([.696786,.527868,.485639]);
const C=`#version 300 es
precision highp float;precision highp int;precision highp sampler2D;precision highp sampler2DArray;precision highp sampler2DShadow;
uniform vec4 uSe;uniform mat4 uVP;uniform vec3 uCam;uniform float uT;uniform vec3 uL[18];
#define SUN uL[0]
#define SC uL[1]
#define L_SG uL[5]
#define L_SD uL[6]
#define L_CL uL[11]
#define L_CD uL[12]
#define L_DS uL[13]
#define L_MX uL[15]
#define SCN (uL[1]*vec3(.27778,.31447,.38168))
#define AUN (uL[7]*vec3(2.5,1.8868,1.35135))
const float PI=3.14159265;
uniform mat4 uV,uIV;uniform vec4 uFe;uniform vec2 uNF,uRes;uniform vec2 uTan;/* uFe: s, 1/tan(s*meta'), rapporto, limite */
vec4 PJ(vec3 p){if(uFe.x<=0.)return uVP*vec4(p,1.);vec3 v=(uV*vec4(p,1.)).xyz;float r=max(length(v),1e-4),l=length(v.xy),th=atan(l,-v.z);vec2 n=(l>1e-6?v.xy/l:vec2(0.))*tan(min(th*uFe.x,1.5))*uFe.y;n.x/=uFe.z;float A=(uNF.y+uNF.x)/(uNF.y-uNF.x),B=2.*uNF.y*uNF.x/(uNF.y-uNF.x);return vec4(n*r,th>uFe.w?1e4*r:A*r-B,r);}
vec3 rayD(vec2 f){vec2 q=f/uRes*2.-1.;if(uFe.x<=0.)return normalize(mat3(uIV)*vec3(q*uTan,-1.));q.x*=uFe.z;float l=max(length(q),1e-6),th=atan(l/uFe.y)/uFe.x;return mat3(uIV)*vec3(q/l*sin(th),-cos(th));}
vec4 enc(vec3 c){c=max(c,0.);return vec4(sqrt(c/(1.+max(c.r,max(c.g,c.b)))),1.);}
vec3 dec(vec3 c){c*=c;return c/max(1.-max(c.r,max(c.g,c.b)),.004);}
vec3 skyB(vec3 d){float h=max(d.y,0.);vec3 c=mix(uL[3],uL[2],1.-exp(-h*2.9));c=mix(c,uL[4],exp(-h*11.)*.66);float s=max(dot(d,L_SD),0.);return c+L_SG*(pow(s,7.)*.24+pow(s,64.)*.45)+uL[14]*s*s*exp(-h*5.);}
uniform vec4 uFg;uniform float uIn,uCop;/* foschia: distanza, strato basso (forza, base, spessore), dentro la nube */
vec3 fog(vec3 c,vec3 p){vec3 v=p-uCam;float l=length(v);v/=l;float a=max(uCam.y-uFg.z,0.)/uFg.w,b=max(p.y-uFg.z,0.)/uFg.w,d=b-a;float lo=abs(d)<.02?exp(-a):(exp(-a)-exp(-b))/d;float od=pow(l/uFg.x,1.08)*exp(-max(min(p.y,uCam.y)-uFg.z,0.)*.00035)+l*uFg.y*lo;vec3 k=skyB(normalize(vec3(v.x,max(v.y,0.)+.015,v.z)));float s=max(dot(v,L_SD),0.);k*=vec3(.965,.99,1.015)+vec3(.20,.12,.02)*s*s*s;vec3 ex=exp(-vec3(.60,.84,1.22)*od);c=c*ex+k*(1.-ex);return mix(c,vec3(.80,.85,.90)*L_CD+vec3(.35,.3,.22)*L_CL*s*s,1.-exp(-l*uIn*.017));}
vec3 amb(vec3 n){vec3 c=n.y>0.?mix(uL[8],uL[7],n.y):mix(uL[8],uL[9],-n.y);return c+uL[10]*max(dot(n,normalize(vec3(SUN.x,.1,SUN.z))),0.);}
float D_(float nh,float a){float d=nh*nh*(a*a-1.)+1.;return a*a/(PI*d*d+1e-6);}
float V_(float nl,float nv,float a){float k=a*.5+.06;return .25/((nl*(1.-k)+k)*(nv*(1.-k)+k));}
uniform mat4 uWM;uniform float uWo;
#define WSH(p) (uWo<.5?1.:wsh(p))
#define WSF uniform sampler2DShadow uWs3;float wsh(vec3 p){float fr=smoothstep(uWo,uWo*.78,distance(p,uCam));if(fr<=0.)return 1.;vec3 s=(uWM*vec4(p,1.)).xyz*.5+.5;vec2 e=abs(s.xy-.5);float m=max(e.x,e.y);if(m>.495||s.z>1.)return 1.;float t=1./2048.,r=0.;for(int i=0;i<2;i++)r+=texture(uWs3,vec3(s.xy+(float(i)-.5)*vec2(1.5,1.1)*t,s.z));return mix(1.,mix(r*.5,1.,smoothstep(.42,.495,m)),fr);}
float snowA(float y){return uSe.x*smoothstep(uSe.y-110.,uSe.y+170.,y);}
vec3 F_(float c,vec3 f){return f+(1.-f)*pow(1.-c,5.);}
`;
const CSKY=`uniform sampler2D uSky;vec4 cld(vec3 d,float lod){if(d.y<.0005)return vec4(0.);float el=asin(clamp(d.y,0.,1.))*57.29578,e0=uL[17].y,k=uL[17].z;el=el<e0?el*k:90.-(90.-el)*(90.-e0*k)/(90.-e0);vec3 t=textureLod(uSky,vec2(atan(d.x,-d.z)/6.2831853+.5+uL[17].x,1.-sqrt(clamp(el/90.,0.,1.))),lod).rgb;t*=t;float l=dot(t,vec3(.3,.5,.2));t=mix(vec3(l),t,mix(.95,.42,smoothstep(.22,.60,l)*uL[17].z*step(1.2,uL[17].z)))*uL[16]*(1.+.75*l*l);if(uL[17].z>1.2)t.r=min(t.r,t.g*.99);if(uCop>0.){float cq=dot(textureLod(uSky,vec2(atan(d.x,-d.z)/6.2831853*.7+.31+uL[17].x,1.-sqrt(clamp(el/90.,0.,1.))),max(lod,3.2)).rgb,vec3(.3,.5,.2));t=mix(t,vec3(.60,.625,.66)*dot(AUN,vec3(.40))*(.60+.95*cq),uCop);}return vec4(t,smoothstep(.0,.05,d.y));}
vec3 env(vec3 d,float r){vec3 c=skyB(d);vec4 k=cld(d,r*8.);c=mix(c,k.rgb,k.a);vec3 g=mix(vec3(.17,.155,.10),vec3(.05,.10,.15),smoothstep(.2,.9,dot(normalize(d.xz+1e-4),vec2(0.,1.))))*(AUN+SCN)*.5;return mix(g,c,smoothstep(-.06-r*.5,.03+r*.5,d.y));}
`;
function prog(vs,fs,extra=''){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const o=gl.createShader(t),src=C.replace('#version 300 es\n','#version 300 es\n'+extra)+s;gl.shaderSource(o,src);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS)){const e=gl.getShaderInfoLog(o),l=+(e.match(/0:(\d+)/)||[])[1];throw Error(e+' >> '+(src.split('\n')[l-1]||'').slice(0,300))}gl.attachShader(p,o)}
 gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));const u={p};for(let i=0,n=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i<n;i++){const a=gl.getActiveUniform(p,i).name.replace('[0]','');u[a]=gl.getUniformLocation(p,a)}return u}
const P={},FSQ=`out vec2 q;void main(){q=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);gl_Position=vec4(q*2.-1.,1.,1.);}`;
let TERF,TERV,BAKV;
function shaders(){
/* cielo */
P.sky=prog(`void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(p,1.,1.);}`,CSKY+`out vec4 o;uniform sampler2D uNz;uniform float uSil,uHz,uAlp;uniform sampler2D uAr;
float h31(vec3 p){p=fract(p*.3183+vec3(.71,.113,.419));p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
vec3 stars(vec3 v){vec3 r=vec3(0.);for(int i=0;i<2;i++){float k=i==0?95.:170.;vec3 p=v*k,id=floor(p);float h=h31(id);if(h>.955){vec3 o=vec3(h31(id+7.),h31(id+13.),h31(id+19.))*.6+.2;float d=length(p-id-o),b=pow(h31(id+31.),3.)*(i==0?1.:.45)+.12;r+=smoothstep(i==0?.16:.24,.02,d)*b*mix(vec3(.75,.85,1.15),vec3(1.15,.95,.75),h31(id+43.))*(.8+.2*sin(uT*3.+h*900.));}}
/* via lattea */float bd=dot(v,normalize(vec3(.55,.42,-.72)));float mw=exp(-bd*bd*16.)*(.35+.9*texture(uNz,v.xz*.35+v.y*.2).r)*(.5+texture(uNz,v.zy*1.1).g);return r*1.1+vec3(.030,.034,.052)*mw*.55;}
void main(){vec3 v=rayD(gl_FragCoord.xy);vec3 c=skyB(v);float s=max(dot(v,L_SD),0.);float dk=smoothstep(.99988,.99996,s);if(L_MX.x>.9&&dk>0.){vec3 q=(v-L_SD)*42.;dk*=.62+.6*texture(uNz,q.xy*.5+q.z*.3+.2).r;}
vec4 k=cld(v,0.);if(uAlp>0.){float zz=atan(v.x,-v.z)+1.30;zz=mod(zz+3.14159,6.28318)-3.14159;k.a*=1.-.85*smoothstep(.24,.11,v.y)*smoothstep(1.05,.65,abs(zz));}c=mix(c,k.rgb,k.a);if(L_MX.x>0.)c+=stars(v)*L_MX.x*.6*smoothstep(.0,.22,v.y)*(1.-smoothstep(.99985,.9999,s));
c+=L_DS*(dk*60.+pow(s,1400.)*5.+pow(s,260.)*.8);float az=atan(v.x,-v.z),nw=uSil*smoothstep(2.05,1.1,abs(az+.35));if(v.y<.2&&nw>0.){vec3 hz=skyB(normalize(vec3(v.x,.02,v.z)));for(int i=0;i<4;i++){float f=float(i),q=az*(1.1+f*.55)+f*3.7+7.;float rd=texture(uNz,vec2(q*.11,.13+f*.21)).r*.62+texture(uNz,vec2(q*.47,.37+f*.17)).g*.26+(1.-abs(texture(uNz,vec2(q*1.7,.61+f*.13)).b*2.-1.))*.12;float hgt=(rd-.34)*(.30-.055*f)*nw-.002;float w=fwidth(v.y)*1.2+1e-5;float a=smoothstep(-w,w,hgt-v.y);float sn=texture(uNz,vec2(q*2.9,v.y*9.+f)).r;vec3 mc=mix(vec3(.13,.175,.22)*AUN*(.85+.3*sn),hz,.70-.13*f);mc=mix(mc,hz,smoothstep(.035,-.01,v.y)*.55);c=mix(c,mc,a);}}if(uAlp>0.&&v.y<.20){float z0=az+1.30;z0=mod(z0+3.14159,6.28318)-3.14159;vec2 q=vec2(z0/2.0+.5,1.-(v.y+max(uCam.y-300.,0.)*4e-6)/.118);if(q.x>0.&&q.x<1.&&q.y>.0&&q.y<1.){vec4 t=textureGrad(uAr,q,vec2(dFdx(v.x)*.5,0.),vec2(0.,fwidth(v.y)*7.2));vec2 nh=t.rg*2.-1.;float nz=sqrt(max(0.,1.-dot(nh,nh)));vec3 bk=normalize(vec3(-v.x,0.,-v.z)),rt=vec3(-v.z,0.,v.x)/max(length(v.xz),1e-4),n=normalize(rt*nh.x*1.25+vec3(0.,1.,0.)*nh.y+bk*nz),SL=normalize(SUN+vec3(0.,.10,0.));float sn=smoothstep(.40-.30*uSe.x,.78-.34*uSe.x,t.b),cv=clamp(t.b*2.2,.35,1.);vec3 al=mix(vec3(.17,.18,.20),vec3(.80,.84,.92),sn);vec3 mc=al*(SCN*(max(dot(n,SL),0.)*.95+.03)+AUN*cv*(.50+.38*n.y))*.86;vec3 hz=skyB(normalize(vec3(v.x,.035,v.z)));float yy=max(v.y,0.),hzf=.36+.60*exp(-yy*34.);c=mix(c,mix(mc,hz,hzf),smoothstep(.12,.88,t.a)*(1.-uIn));}}c=mix(c,skyB(normalize(vec3(v.x,.015,v.z))),exp(-max(v.y,0.)*uHz*mix(2.4,7.,step(.5,uAlp)))*.8);c=mix(c,vec3(.80,.85,.90)*L_CD+vec3(.35,.3,.22)*L_CL*s*s,min(uIn*1.05,.97));o=enc(c);}`);
/* terreno */
TERF=`WSF
in vec3 w;out vec4 o;uniform sampler2D uB,uMap,uNz;uniform sampler2DArray uTA,uTN;uniform vec3 uWing,uWR,uWF;uniform float uWk;
/* il raggio verso il sole incontra la vela: posizione lungo apertura e corda, bordo piu' morbido quanto piu' si e' alti */
float wingSh(vec3 w,float dist){float zk=uWk>3.5?.66:1.;vec3 a=(w-uWing)/zk,U=normalize(cross(uWF,uWR));float sU=dot(SUN,U),h0=(uWing.y-w.y)/zk/max(SUN.y,.05);if(h0<0.||h0>1400.||sU<.03)return 0.;vec3 c0=a+SUN*h0;if(dot(c0,c0)>900.)return 0.;
float Y=0.,X=0.,Z=0.;for(int i=0;i<3;i++){vec3 p=a+SUN*((Y-dot(a,U))/sU);X=dot(p,uWR);Z=dot(p,uWF);float x=min(abs(X),5.0);Y=(uWk<.5||uWk>3.5)?sqrt(max(25.5-x*x,.6))-5.05:-.02*x;}
float e=.03+h0*.0075+dist*.0011,x=abs(X),m;if((uWk<.5||uWk>3.5)){float u=asin(clamp(x/5.2,0.,1.))/1.12,ch=2.75*sqrt(max(.02,1.-pow(min(u,1.),2.6)*.93)),z0=-.35-.28*ch+pow(min(u,1.),2.4)*.38;m=smoothstep(4.68+e,4.68-e,x)*smoothstep(z0-e,z0+e,Z)*smoothstep(z0+ch+e,z0+ch-e,Z);float cl=1.-.16*smoothstep(.40,.5,abs(fract((u*sign(X)*.5+.5)*44.)-.5))*smoothstep(.10,.02,e);m*=.80*cl;}
else{float q=clamp(x/5.04,0.,1.),z0=mix(-1.75,1.02,q),z1=mix(.72,1.62,q)-.35*sin(q*3.14)*.5;m=smoothstep(5.0+e,5.0-e,x)*smoothstep(z0-e,z0+e,Z)*smoothstep(z1+e,z1-e,Z)*.82;}
/* pilota e imbrago */vec3 b=a+(U*((uWk<.5||uWk>3.5)?7.15:uWk<1.5?1.45:2.1)),d=cross(b,SUN);float lf=dot(b-SUN*dot(b,SUN),uWF)*.55;float r=uWk>1.5&&uWk<3.?.62:.40;vec3 s2=b-SUN*dot(b,SUN)-uWF*lf;float pm=smoothstep(r+e,max(r-e,0.),length(s2))*step(0.,dot(b,-SUN)+1e3);
/* fascio dei cordini: un velo appena percepibile da vicino */float ln=0.;if((uWk<.5||uWk>3.5)&&e<.12){float tt=clamp(dot(b,U)/7.,0.,1.);}
return max(m,pm*.85)*exp(-h0*.0022)*smoothstep(1400.,900.,h0);}uniform float uCS;uniform sampler2D uPa,uMc;uniform float uFq;uniform vec4 uRd;uniform vec3 uTw,uRg;
#if MP==2
#define RVV mp.r
#else
#define RVV (mp.b*255.-150.)/105.
#endif
#if MP==0
#define DRY .33
#elif MP==1
#define DRY .36
#else
#define DRY .28
#endif
#if MP==1
const vec3 RA=vec3(.33,.30,.275);
#else
const vec3 RA=vec3(.42,.32,.21);
#endif

const mat2 QR=mat2(.7547,-.6561,.6561,.7547);
vec4 T6(vec2 u,float k,float l){if(k<.01)return texture(uTA,vec3(u,l));vec4 b=texture(uTA,vec3(QR*u*.73+.37,l));return k>.99?b:mix(texture(uTA,vec3(u,l)),b,k);}
vec2 N6(vec2 u,float k,float l){vec2 b=k<.01?vec2(0.):(texture(uTN,vec3(QR*u*.73+.37,l)).rg-.5)*QR,a=k>.99?vec2(0.):texture(uTN,vec3(u,l)).rg-.5;return mix(a,b,k);}
#ifdef SAT
uniform sampler2D uSa,uSm,uVi;uniform vec3 uRm;uniform vec2 uZ2;
#ifdef SKI
#define APZ false
#define BRD .14
#else
#define APZ vi.b>.2
#define BRD .80
#endif
#endif
void main(){vec2 uv=(w.xz+uRg.y+uRg.x*.5)/(uRg.x*uRg.z);vec4 b=texture(uB,uv);vec3 n;n.xz=b.xy*2.-1.;n.y=sqrt(max(.02,1.-dot(n.xz,n.xz)));vec4 mp=texture(uMap,uv);/* flusso, bosco */
vec3 V=uCam-w;float dist=length(V);V/=dist;
#ifdef BAKE
dist=700.;
#endif
vec4 m=texture(uNz,w.xz*.0021),f=dist<3200.?texture(uNz,w.xz*.0173):vec4(.5);float sl=1.-n.y,at=dist<3200.?smoothstep(.488,.512,texture(uNz,vec2(w.x+w.y*.7,w.z-w.y*.6)*.0047+.13).r):0.;
#ifdef SAT
vec2 zc=w.xz-uZ2;bool i1=max(abs(w.x),abs(w.z))<3062.,z2=max(abs(zc.x),abs(zc.y))<3062.,inn=i1||z2;vec2 zp=i1?w.xz:zc;float bk=inn?smoothstep(2880.,3055.,max(abs(zp.x),abs(zp.y))):1.;vec2 zu=vec2((clamp(zp.x,-3064.,3064.)+3072.)/12288.+(i1?0.:.5),(zp.y+3072.)/6144.);vec4 S4=inn?texture(uSa,zu):vec4(0.),S5=bk>0.?texture(uSm,(w.xz+uRm.y)/(2.*uRm.y)):S4;vec3 SA=mix(S4.rgb,S5.rgb,bk);float WD=mix((S4.a-.55)*28.,(S5.a-.55)*100.,bk),WK=mix(1.,2.6,bk);vec3 vi=inn?textureGrad(uVi,zu,dFdx(zu)*.45,dFdy(zu)*.45).rgb:vec3(0.);
#ifdef SEA
WD=-99.;
#endif

#ifdef SKI
float PS=smoothstep(.46,.56,vi.b)*(1.-bk);
#else
float PS=0.;
#endif
/* appezzamenti */if(APZ){vec2 c=mat2(.93,.36,-.36,.93)*w.xz/vec2(74.,41.);c.x+=floor(c.y)*.37;vec2 ci=floor(c);float hs=fract(sin(dot(ci,vec2(12.99,78.23)))*43758.5);SA*=mix(vec3(1.),mix(vec3(.80,.94,.78),vec3(1.20,1.08,1.02),hs),smoothstep(.2,.8,vi.b)*.8);}
/* cortili e giardini del paese */if(vi.g>.1){float q=texture(uNz,w.xz*.0131+.4).b,q2=texture(uNz,w.xz*.041).g;SA=mix(SA,mix(vec3(.070,.090,.034),vec3(.21,.20,.18),smoothstep(.50,.62,q*.7+q2*.3)),vi.g*.75);}
#endif
vec3 al=vec3(0.),N=n;float cav=1.,wr=0.,ws=0.,wd=0.,rg=0.,wt=0.,sno=0.,ms=0.;
#ifdef BAKE
const float FQ=0.;
#else
float FQ=smoothstep(uFq,uFq*1.45,dist);vec3 fal=vec3(0.),fN=n;if(FQ>0.){
#ifdef SAT
fal=SA;
#else
fal=texture(uMc,uv).rgb;fal*=fal;
#endif

#if MP==2
float st=0.;
#else
float st=smoothstep(.16,.40,sl);
#endif
float fd=1.-smoothstep(900.,2400.,dist);
#ifdef SAT
fd*=1.-smoothstep(.62,.72,mp.g);
#endif
if(st<1.&&fd>.01){vec2 ug=w.xz*.0278+(textureLod(uNz,w.xz*.0021,4.5).rg-.5)*.8;
#if MP==2
float idf=mp.b*255.;vec3 q=idf>20.&&idf<140.?texture(uTA,vec3(mat2(.93,-.36,.36,.93)*w.xz*.0278,6.)).rgb/vec3(.53,.355,.118):texture(uTA,vec3(ug,4.)).rgb/vec3(.115,.135,.045);
#else
vec3 q=T6(ug,at,4.).rgb/vec3(.115,.135,.045);
#endif
fal*=mix(vec3(1.),vec3(dot(q,vec3(.3,.5,.2))),.8*(1.-st)*fd);vec2 e=(texture(uTN,vec3(ug,4.)).rg-.5)*1.8*fd*(1.-st);fN=normalize(n+vec3(e.x,0.,e.y));}
#if MP==1
#ifdef SAT
{float kf=smoothstep(.25,.75,mp.g);if(kf>.01){vec4 cp=T6(w.xz*.0156,at,3.);float l=dot(cp.rgb,vec3(.35,.5,.15))/.112;fal*=mix(vec3(1.),mix(vec3(l),cp.rgb/vec3(.109,.128,.054),.40)*(.55+.9*cp.a),kf);float fe=1.-smoothstep(1000.,1700.,dist);if(fe>0.){vec2 e=N6(w.xz*.0156,at,3.)*2.6*kf*fe;fN=normalize(n+vec3(e.x,0.,e.y));}}st=smoothstep(.36,.52,sl)*(1.-kf*.8);}
#else
{float ro=smoothstep(.10,.20,sl+(m.g-.5)*.12)*(1.-smoothstep(.30,.46,sl))*(1.-mp.g);if(ro>.01){vec4 rc=T6(w.xz*.0125+.2,at,3.);fal*=mix(vec3(1.),mix(vec3(dot(rc.rgb,vec3(.35,.5,.15))),rc.rgb,.6)/.105,ro*.85);vec2 e=N6(w.xz*.0125+.2,at,3.)*2.2*ro;fN=normalize(fN+vec3(e.x,0.,e.y));}}
#endif
#endif
if(st>0.){vec2 sw=pow(abs(n.zx)+.02,vec2(3.));vec2 ru=sw.x>sw.y?vec2(w.x,-w.y):vec2(w.z+211.7,-w.y+93.);vec4 r2=T6(ru*.0156,at,6.);vec2 q=N6(ru*.0156,at,6.)*3.2;fal*=mix(vec3(1.),r2.rgb/RA,st*.95);vec3 d=sw.x>sw.y?vec3(q.x,-q.y,0.):vec3(0.,-q.y,q.x);fN=normalize(fN+d*st);}}
#endif
if(FQ<.98){
float fr=smoothstep(8.,60.,dist),nr=1.-smoothstep(45.,200.,dist),nf=1.-smoothstep(500.,1500.,dist);vec2 wq=(textureLod(uNz,w.xz*.0021,4.5).rg-.5)*.8,ug=w.xz*.0278+wq,us=w.zx*.0278+wq.yx+.4;

#if MP==1
float hh=w.y+(m.r-.5)*300.+(f.g-.5)*80.;float rk=smoothstep(950.,1450.,hh);
#ifdef SAT
hh=300.;rk=0.;
#endif
float rw=smoothstep(mix(.225,.09,rk),mix(.31,.20,rk),sl+(f.r-.5)*.09+(m.g-.5)*.07-(mp.g*.05));
#ifdef SAT
rw=smoothstep(.36,.52,sl+(f.r-.5)*.09+(m.g-.5)*.07)*(1.-mp.g*.8);
#endif
#elif MP==2
float rw=0.;
#else
float rw=smoothstep(.13,.30,sl+(f.r-.5)*.13+(m.g-.5)*.09-(mp.g*.05));
#endif
#if MP==1
float sa=0.;
#else
float sa=smoothstep(5.6,3.,w.y+(m.r-.5)*3.+(f.g-.5)*2.5)*(1.-smoothstep(.2,.4,sl));
#endif
float so=smoothstep(.42,.72,mp.r*.75+(f.b-.5)*.55+(m.b-.5)*.5+sl*1.1);so=max(so,smoothstep(.66,.80,m.r*.6+f.g*.4)*.7);
#if MP==1
so=max(so*.55,smoothstep(1020.,1380.,hh)*.95);ms=smoothstep(900.,1250.,hh)*(.55+.45*smoothstep(.35,.6,f.b))+smoothstep(.16,.26,sl+(f.b-.5)*.1)*.45;
#elif MP==0
so*=.86;ms=smoothstep(.085,.17,sl+(f.g-.5)*.10)*.85+mp.g*.35;
#else
so*=.6;ms=smoothstep(.08,.16,sl+(f.g-.5)*.10)*.6;
#endif
so=max(so,mp.g*.55*smoothstep(.35,.6,f.b+.12));
#if MP==0
{float pu=(w.x+1300.)/2700.;if(pu>0.&&pu<1.){vec2 pz=texture(uPa,vec2(pu,.5)).rg;float dz=abs(w.z-pz.r+sin(w.x*.31)*.5+sin(w.x*.11)*.8)/sqrt(1.+pz.g*pz.g);so=max(so,smoothstep(1.25,.45,dz+(f.b-.5)*1.1)*1.2);so=max(so,.55*smoothstep(3.2,1.,dz+(f.g-.5)*3.));}}
#else
{
#if MP==1
float dz=abs(w.z-(734.+420.*sin(w.x/2900.+.4)+130.*sin(w.x/1150.+2.)+90.*sin(w.x/330.)+45.*sin(w.x/140.+1.)));
#else
float dz=abs(w.z-(uRd.x+uRd.y*sin(w.x/uRd.z)+uRd.w*sin(w.x/210.)));dz=min(dz,abs(w.x-(uTw.x+25.*sin((w.z-uTw.y)/300.))));dz=min(dz,abs(w.x-(900.+60.*sin(w.z/400.))));
#endif

#ifdef SAT
dz=1e3;so*=.4;ms*=.35;
#endif
so=max(so,smoothstep(3.1,2.2,dz+(f.b-.5)*.8)*1.35);so=max(so,.5*smoothstep(6.,3.,dz+(f.g-.5)*3.));}
#endif
vec3 nm=vec3(0.);float hw=0.;
vec4 gA=vec4(0.),sA=vec4(0.),rA=vec4(0.),dA=vec4(0.);
bool ng=rw<.68;/* sotto la roccia piena non serve calcolare il resto */
if(ng){if(fr<1.){gA=texture(uTA,vec3(w.xz*.333,0.));vec4 g2=texture(uTA,vec3(mat2(.80,.60,-.60,.80)*w.xz*.217+.31,0.));gA=mix(gA,g2,smoothstep(.34,.66,texture(uNz,w.xz*.061).g));}if(fr>0.)gA=mix(gA,T6(ug,at,4.),fr);vec3 av=vec3(.115,.135,.045);gA.rgb=mix(vec3(dot(gA.rgb,vec3(.3,.6,.1))),gA.rgb,.90);gA.rgb=mix(av,gA.rgb,mix(.95,.75,fr));
vec3 dry=vec3(.265,.232,.128),lush=vec3(.088,.103,.046);gA.rgb*=mix(vec3(1.),mix(lush,dry,smoothstep(DRY,DRY+.44,m.g*.62+f.r*.42-mp.r*.16))/av,.72)*(.72+.56*m.b);
#if MP==1
gA.rgb*=vec3(1.02,1.16,.92);
#elif MP==2
gA.rgb*=vec3(.96,1.14,.92);
#endif
}
vec2 gn=vec2(0.);if(ng&&nr>0.)gn=(texture(uTN,vec3(w.xz*.333,0.)).rg-.5)*nr;if(ng&&nf>0.)gn+=(texture(uTN,vec3(ug,4.)).rg-.5)*nf*.95;
if(ng&&so>.01){if(fr<1.)sA=texture(uTA,vec3(w.xz*.31,1.));if(fr>0.)sA=mix(sA,texture(uTA,vec3(us,5.)),fr);sA.rgb*=.78+.5*m.r;}
vec2 sn=vec2(0.);if(ng&&nr>0.&&so>.01)sn=(texture(uTN,vec3(w.xz*.31,1.)).rg-.5)*nr;if(ng&&nf>0.&&so>.01)sn+=(texture(uTN,vec3(us,5.)).gr-.5)*nf*1.1;
vec3 rn=vec3(0.);if(rw>.01){vec2 sw=pow(abs(n.zx)+.02,vec2(7.));sw/=sw.x+sw.y;vec2 wp=vec2((m.r-.5)*3.,(f.r-.5)*1.4);vec2 ux=vec2(w.z+211.7,-w.y+.6*w.y*0.+93.)+wp,uz=vec2(w.x,-w.y)+wp;/* sw.x -> faccia z */
float k1=1.-smoothstep(70.,380.,dist);vec4 r1=vec4(0.),r2=vec4(0.);vec2 pz=vec2(0.),px=vec2(0.);
if(sw.x>.22){r2+=T6(uz*.0156,at,6.)*sw.x;pz+=N6(uz*.0156,at,6.)*1.15;if(k1>0.){r1+=texture(uTA,vec3(uz*.0833,2.))*sw.x;pz+=(texture(uTN,vec3(uz*.0833,2.)).rg-.5)*k1;}}else sw.y=1.;
if(sw.y>.22){r2+=T6(ux*.0156,at,6.)*sw.y;px+=N6(ux*.0156,at,6.)*1.15;if(k1>0.){r1+=texture(uTA,vec3(ux*.0833,2.))*sw.y;px+=(texture(uTN,vec3(ux*.0833,2.)).rg-.5)*k1;}}
{float q1=max(r2.a,0.);vec2 nn=vec2(sw.x>.22?sw.x:0.,sw.y>.22?sw.y:0.);float t=1./max(nn.x+nn.y,.01);r1*=t;r2*=t;}
rA=vec4(mix(RA*1.02,r1.rgb,k1)*mix(vec3(1.),r2.rgb/RA,mix(1.,.85,k1)),mix(r2.a,r1.a*.6+r2.a*.4,k1));rn=vec3(pz.x*sw.x,-(pz.y*sw.x+px.y*sw.y),px.x*sw.y);
float ly=texture(uNz,vec2((w.x+w.z)*.0007,w.y*.017+m.r*.25)).b;
#if MP==1
rA.rgb*=mix(vec3(.70,.66,.62),vec3(1.16,1.12,1.04),smoothstep(.25,.75,ly*.5+m.r*.5));rA.rgb=mix(rA.rgb,rA.rgb*vec3(1.12,.94,.74),smoothstep(.45,.75,m.g)*.7);
#else
rA.rgb*=mix(vec3(.80,.70,.60),vec3(1.16,1.12,1.04),smoothstep(.25,.75,ly));
#endif
rA.rgb*=1.-.35*mp.r*smoothstep(.2,.6,mp.r);}
if(sa>.01){vec4 d1=texture(uTA,vec3(w.xz*.25,3.)),d2=texture(uTA,vec3(w.zx*.033,3.));dA=mix(d1,d2,fr);float wet=smoothstep(1.7,.25,w.y+(f.g-.5)*1.2+sin(uT*.6+m.g*12.)*.12);dA.rgb*=mix(1.,.42,wet);rg=wet*sa;}

/* pietrisco con muschio, dalla foto */
if(ng&&ms>.02){vec4 s7=fr<1.?texture(uTA,vec3(w.xz*.27+.37,7.)):vec4(.215,.195,.135,.5);vec3 k7=s7.rgb;if(fr>.0)k7=mix(k7,texture(uTA,vec3(w.zx*.021+wq,7.)).rgb*1.05,fr*.85);if(nr>0.)sn+=(texture(uTN,vec3(w.xz*.27+.37,7.)).rg-.5)*nr*.8*min(ms,1.);
#if MP==1
k7=mix(k7,vec3(dot(k7,vec3(.4,.5,.1)))*vec3(1.05,1.,.93),smoothstep(900.,1300.,hh)*.75);
#endif
float q7=clamp(ms+(s7.a-.5)*.5*(1.-fr),0.,1.)*.85;sA.rgb=mix(sA.rgb,k7,q7);so=max(so,ms*.62*smoothstep(.25,.65,f.r*.6+f.b*.5));}
/* campi */
#if MP==2
{float id=mp.b*255.;if(id<140.&&id>6.){id/=32.;vec4 q=clamp(1.-abs(id-vec4(1.,2.,3.,4.)),0.,1.);float a=min(dot(q,vec4(1.)),1.);
mat2 RT=mat2(.93,-.36,.36,.93);vec2 u1=RT*w.xz,uP=vec2(-u1.y,u1.x)*.0833,uM=u1*.0278;vec3 c=vec3(0.);vec2 cn=vec2(0.);float hh=.5;float ql=q.x+q.z+q.w;
if(ql>.01){vec4 t1=vec4(.53,.355,.118,.5),t2=texture(uTA,vec3(uM,6.));if(fr<1.)t1=texture(uTA,vec3(u1*.333,2.));vec3 g=mix(t1.rgb,t2.rgb,mix(.45,1.,fr));hh=mix(t1.a,t2.a,fr);if(nr>0.)cn+=(texture(uTN,vec3(u1*.333,2.)).rg-.5)*nr*1.1*ql;if(nf>0.)cn+=(texture(uTN,vec3(uM,6.)).rg-.5)*nf*1.2*ql;float l=dot(g,vec3(.35,.55,.10))/.393;
float sw=.5+.5*sin(u1.y*1.047);c+=q.x*g*mix(vec3(.90,.92,.95),vec3(1.14,1.08,1.02),smoothstep(.3,.7,m.b));c+=q.z*l*mix(vec3(.070,.128,.028),vec3(.120,.165,.042),smoothstep(.3,.7,m.g));c+=q.w*l*vec3(.50,.395,.205)*mix(.80,1.12,smoothstep(.25,.75,sw))*(.85+.3*f.g);}
if(q.y>.01){vec4 t3=texture(uTA,vec3(uP,3.));c+=q.y*t3.rgb*(.82+.36*m.r);cn+=(texture(uTN,vec3(uP,3.)).gr-.5)*vec2(-1.,1.)*max(nr,nf*.8)*1.5*q.y;hh=mix(hh,t3.a,q.y);}
gA.rgb=mix(gA.rgb,c/max(a,.01),a);gA.a=mix(gA.a,hh,a);gn=mix(gn,cn,a);so*=1.-.97*a;ms*=1.-a;}}
/* cittadina: strade, piazza, cortili */
{vec2 p=w.xz-uTw.xy;float dt=length(p);if(dt<uTw.z*1.25){p=mat2(.984,-.179,.179,.984)*p;vec2 g=abs(fract(p/vec2(64.,48.)+.5)-.5)*vec2(64.,48.);float st=1.-smoothstep(3.1,3.5,min(g.x,g.y));st=max(st,1.-smoothstep(24.,25.,max(abs(p.x),abs(p.y))));float sw=1.-smoothstep(4.6,4.9,min(g.x,g.y));float in_=smoothstep(uTw.z*1.02,uTw.z*.96,dt);vec3 pv=vec3(.20,.19,.175)*(.75+.5*f.g);pv=mix(pv,vec3(.115,.115,.12)*(.85+.3*f.r),st*step(25.,max(abs(p.x),abs(p.y))));float k=max(st,sw)*in_;gA.rgb=mix(gA.rgb,pv,k);gn*=1.-k;so*=1.-k;ms*=1.-k;gA.a=mix(gA.a,.5,k);}}
#endif
/* miscela secondo l'altezza del dettaglio */
ws=smoothstep(.0,.35,so*1.35+(sA.a-gA.a)*.55*nr-.32);al=mix(gA.rgb,sA.rgb,ws);nm.xz=mix(gn,sn,ws)*vec2(2.1);hw=mix(gA.a,sA.a,ws);
wr=smoothstep(.0,.32,rw*1.3+(rA.a-hw)*.5-.28);al=mix(al,rA.rgb,wr);nm=mix(nm,rn*2.7,wr);wd=smoothstep(.1,.6,sa*1.25+(dA.a-.5)*.3);al=mix(al,dA.rgb,wd);nm=mix(nm,vec3((texture(uTN,vec3(w.xz*.25,3.)).rg-.5)*nr*1.2,0.).xzy,wd);
al=mix(al,al*vec3(.52,.50,.40),mp.g*.75*(1.-wr));
#ifdef SAT
{float kf=smoothstep(.25,.75,mp.g)*(1.-wr),l=dot(al,vec3(.35,.5,.15))/.112;
#ifdef BAKE
al=SA;
#else
al=mix(SA*clamp(l,.35,2.2),al*mix(vec3(1.),SA/max(dot(SA,vec3(.35,.5,.15)),.01)*.11,.35),.45*(1.-smoothstep(60.,420.,dist))*(1.-kf));
if(kf>.01){float kn=kf*smoothstep(18.,90.,dist);vec4 cp=T6(w.xz*.0156,at,3.);float q=dot(cp.rgb,vec3(.35,.5,.15))/.112;al=mix(al,SA*mix(vec3(q),cp.rgb/vec3(.109,.128,.054),.40)*(.55+.9*cp.a),kn);vec2 e=N6(w.xz*.0156,at,3.)*2.6;nm=mix(nm,vec3(e.x,0.,e.y),kn);hw=mix(hw,.25+.75*cp.a,kn);}
#endif
}
#elif MP<2
al=mix(al,mix(vec3(.050,.076,.024),vec3(.036,.054,.022),float(MP))*(.65+.7*f.b),smoothstep(.12,.75,mp.g)*.80*smoothstep(160.,650.,dist)*(1.-.6*wr));
#endif
#ifdef SAT
{float gv=smoothstep(-6.*WK,-1.*WK,WD+(f.g-.5)*3.*WK);if(gv>0.){vec3 pb=mix(vec3(.24,.225,.195),vec3(.15,.145,.13),f.r)*(inn?1.:.8);al=mix(al,pb,gv*.8);nm*=1.-.5*gv;wt=smoothstep(-.7*WK,.7*WK,WD);nm*=1.-wt;al=mix(al,mix(vec3(.040,.066,.060),vec3(.0085,.025,.034),smoothstep(0.,10.,WD)),wt);}}
#elif MP>0
{float rv=RVV;if(rv>.0){float gv=smoothstep(.12,.42,rv+(f.g-.5)*.2);vec4 d3=texture(uTA,vec3(w.xz*.21,7.));vec3 pb=vec3(dot(mix(d3.rgb,vec3(.20),fr),vec3(.4,.4,.2)))*vec3(2.05,1.98,1.80)*(.8+.4*f.r);
#if MP==2
pb*=vec3(.62,.58,.50);
#endif
al=mix(al,pb,gv);wr*=1.-gv;ws=mix(ws,1.,gv);wt=smoothstep(.62,.76,rv);nm*=1.-wt;
#if MP==2
al=mix(al,mix(vec3(.075,.088,.050),vec3(.018,.042,.040),smoothstep(.66,.98,rv))*(.85+.3*m.g),wt);
#else

#ifdef SAT
al=mix(al,mix(vec3(.050,.085,.080),vec3(.010,.030,.042),smoothstep(.70,1.,rv)),wt);
#else
al=mix(al,mix(vec3(.10,.17,.165),vec3(.020,.060,.066),smoothstep(.70,1.,rv)),wt);
#endif

#endif
}}
#endif
#if MP==1 && !defined(SAT)
float vm=textureLod(uNz,w.xz*.000105+.21,2.).r;float snl=mix(1180.,2350.,smoothstep(.47,.60,vm));sno=smoothstep(snl,snl+260.,w.y+(m.r-.5)*330.+(f.g-.5)*110.+(1.-b.w)*160.)*smoothstep(.62,.36,sl+(f.b-.5)*.18);sno=max(sno,smoothstep(snl+380.,snl+650.,w.y)*smoothstep(.74,.52,sl+(f.b-.5)*.2));al=mix(al,vec3(.80,.83,.88),sno);nm*=1.-.75*sno;
#endif
N=normalize(n+nm);cav=mix(1.,smoothstep(-.05,.62,hw),nr*.75);
#ifdef BAKE
o=vec4(sqrt(clamp(al*mix(.92,1.,b.w),0.,1.)),1.);return;
#endif
}
#ifndef BAKE
al=mix(al,fal,FQ);N=normalize(mix(N,fN,FQ));
#if MP>0
#ifdef SAT
if(FQ>0.){float w2=smoothstep(-.7*WK,.7*WK,WD),gv=smoothstep(-6.*WK,-1.*WK,WD)*(1.-w2);wt=max(wt,FQ*w2);al=mix(al,vec3(.20,.19,.165)*(inn?1.:.8),gv*.7*FQ);al=mix(al,mix(vec3(.040,.066,.060),vec3(.0085,.025,.034),smoothstep(0.,10.,WD)),w2*FQ);}
/* paese */if(inn){float u_=smoothstep(.30,.75,vi.g)*(1.-wt)*(1.-bk)*smoothstep(.72,.86,n.y);if(u_>0.){float t_=texture(uNz,w.xz*.031).r,t2=texture(uNz,w.xz*.0083+.4).r;al=mix(al,mix(vec3(.235,.215,.190),vec3(.365,.325,.270),smoothstep(.35,.65,t2))*(.78+.44*t_),u_*.80);N=normalize(mix(N,n,u_*.7));}}
/* strade */if(inn){float rd=(vi.r-.5)*28.,e=max(.35,dist*.0011),pd_=smoothstep(.79,.91,n.y),k=smoothstep(-e,e,rd+1.1)*(1.-wt)*(1.-bk)*pd_,s=smoothstep(-e,e,rd+2.3)*(1.-wt)*(1.-bk)*pd_;if(s>0.){al=mix(al,vec3(.34,.31,.26),s*.6*min(1.,1400./dist+.3));al=mix(al,vec3(.088,.090,.098)*(.8+.4*f.r),k*min(1.,2200./dist+.45));N=normalize(mix(N,n,k));}}
#else
if(FQ>0.){wt=max(wt,FQ*smoothstep(.62,.76,RVV));}
#endif
#ifdef SAT
{float fo=smoothstep(.25,.75,mp.g),l=dot(al,vec3(.35,.5,.15)),q=uSe.x+uSe.z>0.?texture(uNz,w.xz*.0061+.2).r:.5,dr=(1.-wt)*(1.-smoothstep(.40,.55,sl));
if(uSe.z>0.){vec3 t=mix(vec3(2.9,1.55,.34),vec3(2.5,1.95,.40),smoothstep(.35,.65,q));al=mix(al,l*t,.80*uSe.z*fo*BRD*dr*smoothstep(60.,220.,dist));al=mix(al,l*vec3(1.42,1.02,.46),.55*uSe.z*(1.-fo)*dr);}
if(uSe.w>0.){al=mix(al,al*vec3(.86,1.20,.78),uSe.w*dr*(1.-.5*fo));float fl=texture(uNz,w.xz*.37).g*texture(uNz,w.xz*.053).r;al=mix(al,vec3(.50,.44,.09),uSe.w*(1.-fo)*dr*smoothstep(.36,.46,fl)*.55*(1.-smoothstep(60.,420.,dist)));}
if(uSe.x>0.){al=mix(al,l*vec3(1.42,1.12,.92),uSe.x*dr*mix(.55,BRD*.85,fo));
float s4=dist<90.?texture(uNz,mat2(.8,.6,-.6,.8)*w.xz*.43).b:.5,s3=dist<260.?texture(uNz,mat2(.93,-.36,.36,.93)*w.xz*.077).b*.65+texture(uNz,w.zx*.131+.4).g*.35:.5,s2=dist<900.?texture(uNz,w.xz*vec2(.043,.036)+.3).g:.5;
float sn=snowA(w.y+(m.r-.5)*230.+(f.g-.5)*150.+(b.w-.8)*-60.)*(1.-wt)*smoothstep(.64,.40,sl+(f.b-.5)*.22);
#ifdef SEA
sn*=smoothstep(40.,120.,w.y);
#endif
sn*=mix(1.,.06+.40*smoothstep(.38,.66,f.r*.5+q*.5),fo*smoothstep(15.,120.,dist)*(1.-.35*uSe.x*(1.-BRD)));sn=max(sn,PS*uSe.x*(1.-wt));
float rdk=0.;if(inn){float r_=(vi.r-.5)*28.;rdk=smoothstep(-1.2,.6,r_)*(1.-bk);}sn*=1.-.80*rdk*(1.-PS);
float t=.80+(.18*(f.b-.5)*(1.-PS)+.13*(s2-.5)*(1.-smoothstep(300.,900.,dist))+.20*(s3-.5)*(1.-smoothstep(35.,130.,dist))+.10*(m.g-.5)+.20*(s4-.5)*(1.-smoothstep(25.,90.,dist)));t=mix(t,t+.05,PS);
al=mix(al,vec3(.80,.84,.90)*t,sn);N=normalize(mix(N,normalize(n+vec3((s2-.5)*.16+(s3-.5)*.26,0.,(s3-.5)*.20+(s4-.5)*.34)*(1.-smoothstep(40.,190.,dist))),sn*.92));sno=sn;ws=max(ws,sn);
#ifdef SKI
/* bordo della pista battuta: un filo d'ombra */al*=1.-.10*sn*smoothstep(.10,.0,abs(vi.b-.50))*(1.-bk);
#endif
}}
#endif
if(wt>0.){{vec4 wv=texture(uNz,w.xz*.021+vec2(uT*.012,uT*.004)),wx=texture(uNz,w.zx*.083-vec2(uT*.03,uT*.017));float wk=exp(-dist*.0016);N=normalize(mix(N,vec3((wv.r-.5)*.16*wk+(wx.g-.5)*.13*wk,1.,(wv.b-.5)*.16*wk+(wx.r-.5)*.13*wk),wt));}}
#endif
#endif
float sh=smoothstep(.04,.96,b.z);if(dist<340.)sh*=WSH(w+n*.35);
sh*=1.-wingSh(w,dist);
sh*=1.-.72*smoothstep(.62,.72,texture(uNz,w.xz*.00021+vec2(uT*.00028,.1)).r);
float nl=dot(N,SUN),g=max(dot(n,SUN),0.);sh*=mix(1.,cav,.55*(1.-clamp(nl,0.,1.)*.6));float ao=b.w*mix(.92,cav,.8);
vec3 bounce=al*vec3(.30,.26,.18)*SCN*(1.-n.y)*.7;vec3 c=al*(amb(N)*ao+bounce*ao+SC*max(nl,0.)*smoothstep(-.05,.12,g)*sh);
/* erba controluce */float gw=(1.-ws)*(1.-wr)*(1.-wd);c+=al*vec3(1.2,1.25,.5)*SCN*pow(max(dot(-V,SUN),0.),3.)*.9*sh*gw;
vec3 H=normalize(V+SUN);float ro=mix(.85,.35,rg);c+=SC*D_(max(dot(N,H),0.),ro*ro)*.02*max(nl,0.)*sh*(1.+6.*rg);if(rg>.01)c+=skyB(reflect(-V,n))*rg*F_(max(dot(n,V),0.),vec3(.03)).x*.8;if(wt>.01){vec3 R=reflect(-V,N);R.y=abs(R.y);c+=wt*(skyB(R)*F_(max(dot(N,V),0.),vec3(.03)).x+SC*min(D_(max(dot(N,H),0.),.02),30.)*.03*sh);}c+=sno*vec3(.10,.13,.20)*AUN*ao;
#if MP==2
if(L_MX.y>0.){/* lampioni della cittadina */vec2 p=w.xz-uTw.xy;float dt=length(p);if(dt<uTw.z*1.1){p=mat2(.984,-.179,.179,.984)*p;vec2 g=abs(fract(p/vec2(64.,48.)+.5)-.5)*vec2(64.,48.);float a=min(length(g),min(length(vec2(g.x,g.y-24.)),length(vec2(g.x-32.,g.y))));c+=al*vec3(1.5,.80,.32)*L_MX.y*(.75*exp(-a*a*.011)+.10)*smoothstep(uTw.z*1.05,uTw.z*.8,dt);}}
#endif
o=enc(fog(c,w));}`;
TERV=`layout(location=0)in vec3 a;uniform vec3 uTile,uRg;uniform sampler2D uH,uNz;out vec3 w;void main(){ivec2 m=ivec2(uRg.z-1.);vec2 f=uTile.xy+a.xy*uTile.z;ivec2 t=min(ivec2(f),m);float h=texelFetch(uH,t,0).r;if(uTile.z<1.){/* da vicino: superficie curva al posto dei gradini, con rilievo di roccia dove e' ripido */ivec2 i=ivec2(f+.5);vec2 d=f-vec2(i),e=1.-2.*d,g=1.+2.*d;vec3 X=vec3(.125*e.x*e.x,.75-d.x*d.x,.125*g.x*g.x),Y=vec3(.125*e.y*e.y,.75-d.y*d.y,.125*g.y*g.y);float r[9];h=0.;for(int k=0;k<9;k++){r[k]=texelFetch(uH,clamp(i+ivec2(k%3-1,k/3-1),ivec2(0),m),0).r;h+=r[k]*X[k%3]*Y[k/3];}float sl=length(vec2(r[5]-r[3],r[7]-r[1]))/(2.*uRg.x);vec2 q=f*uRg.x;h+=((textureLod(uNz,q*.031,0.).r-.5)*2.6+(textureLod(uNz,q*.13,0.).g-.5)*1.1)*smoothstep(.45,1.3,sl);}
w=vec3(f*uRg.x-uRg.y,h).xzy;w.y-=a.z*max(uTile.z*4.,.6)*uRg.x*.4;gl_Position=PJ(w);}`;BAKV=`uniform sampler2D uD2;out vec3 w_;void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);w_=vec3(p,0.);gl_Position=vec4(p,0.,1.);}`;
/* mare */
P.sea=prog(`layout(location=0)in vec2 a;void main(){vec3 p=vec3(uCam.x+a.x,0.,uCam.z+a.y);gl_Position=PJ(uCam+(p-uCam)*.9985);}`,CSKY+
`out vec4 o;uniform vec3 uRg,uRm;uniform sampler2D uD,uDm,uW,uFo,uNz;uniform float uWs;
vec3 wv(vec2 p,float l){return texture(uW,p/l).rgb*vec3(7.,7.,1.)-vec3(3.5,3.5,0.);}
void main(){vec3 V=-rayD(gl_FragCoord.xy);float l=uCam.y/max(V.y,1e-4);if(l>9e4)l=9e4;vec3 w=uCam-V*l;w.y=0.;vec2 e=abs(w.xz);float me=max(e.x,e.y);float dep=me<uRg.y-14.?-texture(uD,(w.xz+uRg.y+uRg.x*.5)/(uRg.x*uRg.z)).r:me<uRm.y-90.?-texture(uDm,(w.xz+uRm.y+uRm.x*.5)/(uRm.x*uRm.z)).r:42.;if(dep<-.12)discard;float s=max(dep,0.),sd=s/.045;vec4 nz=texture(uNz,w.xz*.0011),n2=texture(uNz,w.xz*.0074);
mat2 R=mat2(.94,.34,-.34,.94),Q=mat2(.97,-.24,.24,.97);float t=uT;
vec3 a=wv(w.xz+vec2(0.,t*4.6),190.),b=wv(R*w.xz+vec2(0.,t*3.1),61.),c=vec3(0.),d=vec3(0.);if(l<2600.)c=wv(Q*w.xz+vec2(0.,t*1.7),17.3);if(l<520.)d=wv(R*w.xz+vec2(t*.3,t*.8),4.7);
float f1=exp(-l*.00042),f2=exp(-l*.0022),f3=exp(-l*.009);float gust=.55+.9*smoothstep(.25,.75,nz.r*.6+n2.g*.4);
vec2 g=(a.xy*.034+b.xy*.042*f1+c.xy*.055*f2+d.xy*.055*f3)*(.45+uWs*.085)*gust;g*=mix(1.,.55,exp(-s*.5));
vec3 n=normalize(vec3(-g.x,1.,-g.y));float NV=max(dot(n,V),.0);float ro=mix(.09,.26,1.-f2)+.05*(1.-f1);
float F=.02+.98*pow(1.-NV,5.)*(1.-ro*1.1);vec3 r=reflect(-V,n);r.y=abs(r.y)+.02+ro*.10+.05*(1.-f1);r=normalize(r);
vec3 deep=mix(vec3(.004,.034,.080),vec3(.007,.056,.112),nz.b),mid=vec3(.006,.190,.235),sh=vec3(.075,.440,.420);
vec3 col=mix(mid,deep,1.-exp(-s*.12));col=mix(sh,col,1.-exp(-s*.23));{float bt=smoothstep(.45,.75,nz.r*.5+n2.g*.5);col=mix(col,vec3(.012,.055,.050),bt*.55*exp(-s*.16)*smoothstep(.6,3.,s));}col=mix(vec3(.36,.335,.25),col,smoothstep(-.15,1.1,s));
float sss=pow(max(dot(-V,SUN),0.),3.)*max(a.y*.12+b.y*.08,0.);col+=vec3(.01,.10,.09)*SCN*sss;
vec3 k=col*(SC*max(SUN.y,.12)*.42+uL[7]*vec3(1.05,.981,.838));k=mix(k,env(r,ro*.8+.22*(1.-f1)),F);
vec3 H=normalize(V+SUN);float al=ro*ro+.0025;k+=SC*min(D_(max(dot(n,H),0.),al),260.)*F_(max(dot(V,H),0.),vec3(.02))*.25*max(n.y,0.)*1.6;
/* schiuma */
float fo=0.;float pre=a.z*.75+b.z*.65*f1+(gust-1.)*.35;if(sd<215.||pre>.52-.04*uWs){float la=texture(uFo,w.xz/23.+vec2(0.,t*.012)).r,lb=texture(uFo,(R*w.xz)/7.1+vec2(t*.01,0.)).r,lc=texture(uFo,w.xz/61.+nz.rg*.3).r;float lace=la*.65+lb*.5;
float ph=sd/39.+t*.078+n2.r*.85+nz.g*2.6,id=floor(ph),fp=ph-id;float am=fract(sin(id*12.9+floor(w.x/90.+n2.b*2.)*3.7)*43758.5);
float amp=smoothstep(95.,18.,sd+n2.g*48.+am*44.)*(.34+.10*uWs);float crest=smoothstep(0.,.035,fp)*smoothstep(.20,.045,fp);float trail=smoothstep(.0,.05,fp)*exp(-fp*3.4);
fo=crest*amp*(.62+.6*lace)+trail*amp*smoothstep(.22,.75,lace+trail*.35)*.95;
float run=sd+sin(t*.55+nz.g*14.+w.x*.012)*7.+n2.b*8.;fo=max(fo,smoothstep(20.,3.,run)*smoothstep(.18,.62,lace+smoothstep(12.,0.,run)*.55));
fo=max(fo,smoothstep(95.,20.,sd)*smoothstep(.62,1.05,la+lc*.5)*.4);
float wc=smoothstep(.55-.035*uWs,1.15-.04*uWs,a.z*.75+b.z*.65*f1+(gust-1.)*.35)*smoothstep(.25,.8,lace+.2)*(1.-exp(-s*.6));fo=max(fo,wc*mix(.55,.85,f2));
}
k=mix(k,vec3(.80,.84,.86)*(SC*max(SUN.y,.12)*.75+uL[7]*vec3(1.15,1.019,.838)),clamp(fo,0.,1.)*.94);k*=1.-.35*smoothstep(.62,.72,texture(uNz,w.xz*.00021+vec2(uT*.00028,.1)).r);o=enc(fog(k,w));}`);
/* oggetti PBR */
const NM=48,PF=(st)=>CSKY+`uniform float uFd,uCut;in vec3 w,n,lp,ln,col;flat in float miI;float mi;in float tt;uniform float uRk;uniform vec3 uGl;/* luce propria: strumenti accesi di notte, anelli */uniform float uFree;uniform sampler2D uB2,uB3;uniform vec3 uRg,uRm;vec4 SB(vec2 x,float l){vec2 u=(x+uRg.y+uRg.x*.5)/(uRg.x*uRg.z),e=abs(u-.5);return max(e.x,e.y)<.4985?textureLod(uB2,u,l):textureLod(uB3,(x+uRm.y+uRm.x*.5)/(uRm.x*uRm.z),max(l-2.,0.));}
WSF
uniform float uPart,uMot,uWr,uTk;uniform vec3 uSu,uSd,uHc,uHd;uniform sampler2D uTx;in vec3 pr;flat in vec3 dt;in float ao;out vec4 o;uniform sampler2DArray uFN,uTA,uTN,uTW,uTV;uniform sampler2DShadow uSh;uniform mat4 uSM;uniform float uShOn;
float shd(vec3 p){if(uShOn<.5)return 1.;vec4 q=uSM*vec4(p,1.);vec3 s=q.xyz*.5+.5;if(any(greaterThan(abs(s.xy-.5),vec2(.49)))||s.z>1.)return 1.;float r=0.;for(int i=0;i<4;i++){float a=float(i)*2.4+gl_FragCoord.x*1.7+gl_FragCoord.y*2.3;r+=texture(uSh,vec3(s.xy+vec2(cos(a),sin(a))*sqrt(float(i)+.5)*.0019,s.z-.0012));}return r/4.;}
float rb(vec3 p,vec3 c,vec3 h,float r){vec3 q=abs(p-c)-h+r;return length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-r;}
float sn(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
float seat(vec3 p){float t=1.+.30*smoothstep(.08,.46,p.y),q=smoothstep(-.24,.24,p.z);
 float k=rb(vec3(p.x*t,p.y,p.z-.10*p.y),vec3(0,.14,.232),vec3(.178,.315,.098),.092)*.9,s=rb(p,vec3(0,-.115,.06),vec3(.195,.085,.26),.075),d=rb(vec3(abs(p.x)+.4*min(p.z,0.)*min(p.z,0.),(p.y+.075)/(.42+.78*q)-.075,p.z),vec3(.186,.01,.02),vec3(.030,.125,.215),.029)*.72;return sn(sn(k,s,.09),d,.05);}
vec3 bmp(vec3 N,float h){vec3 sx=dFdx(w),sy=dFdy(w),r1=cross(sy,N),r2=cross(N,sx);float d=dot(sx,r1);return normalize(abs(d)*N-sign(d)*(dFdx(h)*r1+dFdy(h)*r2)+1e-9*N);}
void main(){mi=miI;
#ifndef STAT
if(uCut>1.1&&uPart>1.5&&uPart<2.5&&length(uCam-w)<.21)discard;
if(uCut>0.&&(uPart>1.5&&uPart<2.5||uPart>7.5&&uPart<8.5)&&dot(normalize(n),normalize(uCam-w))<-.35){if(uCut<1.5)discard;o=vec4(1.,0.,1.,1.);return;}
if(uPart>8.5&&lp.y>.127)discard;
#endif
vec3 V=normalize(uCam-w),N=normalize(n);vec3 al=col,EM=vec3(0.);float EG=0.;float ro=pr.x,me=pr.y,A=ao;
#ifndef STAT
 if(uMot>.5&&uPart>1.5&&uPart<2.5&&(mi>4.5&&mi<5.5||mi>2.5&&mi<3.5)){float h=seat(lp);if(mi>4.||h<.022&&(lp.z>-.01||lp.y<.03)){mi=lp.z<-.01&&abs(lp.x)<.165&&lp.y>-.06?(lp.y<.066?3.:5.):h<.011?3.:5.;al=mi<4.?vec3(0.0340,0.0380,0.0450):uSu*1.04;ro=mi<4.?0.8000:0.6800;}}
 if(uPart>6.5&&uPart<7.5&&(mi>10.5&&mi<11.5||mi>2.5&&mi<3.5)){mi=lp.z<mix(-.135,.215,smoothstep(-.08,.36,lp.y))+.022?3.:11.;if(mi<4.)al=vec3(0.0340,0.0380,0.0450),ro=0.8000;}
#endif
#ifndef STAT
#define AA(x) clamp(.5-(x)/max(fwidth(x),1e-5),0.,1.)
#define TX(u,v,RW) ((u)>0.&&(u)<1.&&(v)>0.&&(v)<1.?textureGrad(uTx,vec2(u,((v)+RW)*.5),vec2(dFdx(u),dFdx(v)*.5),vec2(dFdy(u),dFdy(v)*.5)).r:0.)
{const vec3 OR=vec3(.66,.13,.022),WH=vec3(.70,.70,.68);
if((uPart>.5&&uPart<1.5||uPart>6.5&&uPart<7.5)&&mi>10.5&&mi<11.5){al=vec3(.0165,.0185,.026);ro=.46;vec3 ng=normalize(ln);
 if(abs(lp.x)>.105){/* fascia: scende dalla spalla lungo il dorso e gira sotto la coscia */const vec2 K[8]=vec2[8](vec2(.415,.475),vec2(.335,.335),vec2(.250,.170),vec2(.165,.015),vec2(.075,-.095),vec2(-.030,-.148),vec2(-.170,-.158),vec2(-.375,-.138));vec2 p=lp.zy;float bd=9.,L=0.,al0=0.,sd=0.;for(int i=0;i<7;i++){vec2 d=K[i+1]-K[i],e=p-K[i];float l=length(d);vec2 u=d/l;float t=clamp(dot(e,u),0.,l);vec2 r=e-u*t;float q=length(r);if(q<bd){bd=q;al0=L+t;sd=e.x*u.y-e.y*u.x;}L+=l;}
  float wd=mix(.050,.027,smoothstep(.0,.42,al0)),bn=AA(max(bd-wd,-al0));vec3 bc=mix(vec3(.17,.174,.18),vec3(.60,.61,.62),max(AA(al0-.155+sd*1.2),AA(L-.135-al0)));al=mix(al,bc*(.93+.10*step(.5,fract(al0*140.))),bn);
  float dir=lp.x>0.?1.:-1.,u=(al0-.205)/.36,v=.5-sd/.050;if(dir<0.)u=1.-u;al=mix(al,WH*1.05,TX(u,v,0.));
  /* targhetta arancio in coda alla fascia */float c0=L-.066;al=mix(al,vec3(.70,.17,.018),AA(max(abs(al0-c0)-.021,abs(sd)-.017)));al=mix(al,vec3(.05,.22,.55),AA(max(abs(abs(al0-c0)-.040)-.007,abs(sd)-.007)));}
 if(uPart<1.5&&ng.y>.35){float s=(.04-lp.z)/1.46;al=mix(al,al*.62,AA(abs(lp.x)-.085+.03*s));float u2=lp.x/.215+.5,v2=(.905-s)/.047;al=mix(al,WH,TX(u2,v2,0.));}}
else if(uPart>1.5&&uPart<2.5){if((mi>2.5&&mi<3.5)||(mi>14.5&&mi<15.5)){float st=max(abs(abs(lp.x)-.085)-.010,.2-lp.z);al=mix(vec3(.034,.038,.045),OR,AA(st));if(lp.z>.25){float u=lp.x/.145+.5,v=.5-(lp.y-.30)/.036;al=mix(al,WH,TX(u,v,uMot));}}}
if(uWr>1.5&&uPart>2.5&&uPart<3.5&&mi>29.5&&mi<30.5&&lp.y<.578+.10*max(0.,.02-lp.z)){/* scaldacollo */float k=sin(lp.y*420.+sin(atan(lp.x,lp.z-.05)*3.)*2.);al=mix(uSd,vec3(.05),.5)*(.86+.14*k);ro=.95;}
if(uPart>7.5&&uWr<.5&&mi>4.5&&mi<5.5&&tt>.335+.012*sin(tt*3.+lp.x*60.))discard;
if(uPart>7.5){if(mi>4.5&&mi<5.5){/* giacca: pannelli elasticizzati, cuciture, rinforzo al gomito, polsino */const vec3 S0=vec3(0.1850,0.3850,0.0550),E0=vec3(0.3649,0.3438,-0.1752),W0=vec3(0.3350,0.5450,-0.3450);vec3 u0=normalize(E0-S0),u1=normalize(W0-E0);float l0=dot(E0-S0,u0),t0=clamp(dot(lp-S0,u0),0.,l0),t1=max(dot(lp-E0,u1),0.);vec3 g=normalize(mix(normalize(lp-S0-u0*t0),normalize(lp-E0-u1*t1),smoothstep(.46,.60,tt)));float un=dot(g,vec3(-.62,-.62,.10)),e1=un-.60+.08*sin(tt*7.);float cu=.955-tt,el=max(abs(tt-.535)-.062,.18-dot(g,vec3(.62,-.10,.78)));vec3 MU=uSu,CH=uSd;al=mix(MU,CH,AA(-e1));al*=1.-.45*AA(abs(e1)-.022);al=mix(al,CH*(1.+.7*step(.5,fract(tt*90.))),AA(el)*step(uWr,1.5));al=mix(al,vec3(.62,.60,.55),AA(abs(tt-.885)-.0042)*step(e1,0.));al=mix(al,CH,AA(cu));if(uWr<.5){al=mix(uSu,uSd,AA(.318-tt));al*=1.-.4*AA(abs(tt-.300)-.0018);}al*=1.-.35*AA(abs(tt-.30)-.0022);ro=.68;}}

if(uPart>1.5&&uPart<2.5&&mi>4.5&&mi<5.5){float ax=abs(lp.x),y=lp.y,fr=step(lp.z,.04);
if(uWr>1.5){/* guscio imbottito: carre' e fianchi scuri, zip in contrasto, taschino */float fl_=max(.128+.05*smoothstep(.05,.34,y)-ax,y-.345),yk=.395-.16*ax-y+.10*step(.04,lp.z);al=mix(uSu,uSd,max(AA(yk),AA(fl_)));al=mix(al,uSd*.8,AA(y+.066));float pz=max(abs(y-.300-.35*(lp.x-.05))-.0028,abs(lp.x-.055)-.030);al=mix(al,vec3(.012),AA(pz-.0022)*fr);al=mix(al,vec3(.70,.24,.03),AA(pz)*fr);al=mix(al,vec3(.012),AA(ax-.0068)*fr);al=mix(al,vec3(.70,.24,.03),AA(ax-.0022)*fr);ro=.50;}
else{al=uSu*1.04;al=mix(al,uSd,AA(.140+.02*sin(y*9.)-ax)*AA(y-.30));al*=1.-.4*AA(abs(ax-.140-.02*sin(y*9.))-.0014)*step(y,.30);al=mix(al,vec3(.012),AA(ax-.0042)*fr);}
float cx=mix(.098,.128,smoothstep(.05,.42,y)),la=abs(ax-cx),on=step(.014,y);float ch=1.;al=mix(al,vec3(.034,.038,.045),AA(la-.0365)*on);al=mix(al,vec3(.016,.017,.019),AA(la-.0125)*on);float be=abs(y-.030)-.0180;al=mix(al,vec3(.026,.029,.034),AA(be));if(max(AA(la-.0365)*on,AA(be))>.5)ro=.8;}

if(uTk>.01&&uPart>2.5&&uPart<3.5&&lp.z<-.035&&lp.y>.50&&lp.y<.605&&!(mi>29.5&&mi<30.5||mi>39.5&&mi<40.5))discard;if(uTk>.01&&uPart>2.5&&uPart<3.5&&lp.z<.0&&(mi>29.5&&mi<30.5||mi>39.5&&mi<40.5)){float q=length(vec2(lp.x/.0175,(lp.y-.5575+.0055*uTk)/(.0010+.0068*uTk)));al=mix(al,vec3(.030,.008,.008),AA(q-1.));al=mix(al,vec3(.62,.60,.55),AA(q-.92)*step(.0008,lp.y-.5575+.0010*uTk)*step(.35,uTk));}if(uPart>2.5&&uPart<3.5){if(mi>7.5&&mi<8.5){al=uHc;ro=uHd.x;if(uHd.y>.5){/* banda centrale */float bz=abs(lp.x);al=mix(al,vec3(.62,.045,.022),AA(abs(bz-.020)-.0055)*step(.60,lp.y));}if(uHd.y>1.5){/* trama di carbonio */vec2 q=floor(vec2(lp.x+lp.z*.6,lp.y)*150.);al*=.72+.56*mod(q.x+q.y,2.);}if(lp.z<.05&&lp.y>.68){float e=length(vec2(lp.x/.0300,(lp.y-.7190)/.0122));al=mix(al,vec3(.030,.040,.30),AA(e-1.));al=mix(al,vec3(.80),AA(abs(e-.93)-.030));float u=.5-lp.x/.044,v=.5-(lp.y-.7190)/.0125;al=mix(al,vec3(.85),TX(u,v,0.));}if(lp.y<.60&&lp.z<.02){float u=.5-lp.x/.085,v=.5-(lp.y-.545)/.0235;al=mix(al,vec3(.80),TX(u,v,0.));}}else if(mi>8.5&&mi<9.5){float q=smoothstep(.55,1.,ao);al=mix(vec3(.006,.007,.009),vec3(.060,.064,.070),q);ro=.05;}}
else if(uPart>3.5&&uPart<4.5){if(lp.z>.05){float u=lp.x/.27+.5,v=.5-lp.y/.0675;al=mix(al,vec3(.02,.03,.05),TX(u,v,1.));}}
else if(uPart>4.5&&uPart<5.5){float u=(dot(n,uCam-w)<0.?-lp.x:lp.x)/.60+.5,v=.5-(lp.y-.755)/.15;al=mix(vec3(.022,.026,.034),WH,TX(u,v,1.));float bd=min(.31-abs(lp.x),.080-abs(lp.y-.755));al=mix(al,OR,AA(bd-.006));}}
#endif
#ifdef STAT
if(mi>34.5&&mi<35.5){vec3 q=lp;float x=abs(q.x),un=step(w.y,uCam.y);float bar=smoothstep(.35,.65,.5+.5*sin((q.z*1.+x*.18)*230.+sin(x*60.)*1.2)),mot=fract(sin(dot(floor(q.xz*vec2(90.,55.)),vec2(12.9,78.2)))*43758.5);
vec3 br=mix(vec3(.075,.042,.022),vec3(.19,.115,.060),mot*.7+.3*bar);br=mix(br,vec3(.045,.026,.016),smoothstep(.40,.56,x));
vec3 cr=mix(vec3(.50,.41,.30),vec3(.20,.12,.07),bar*.55);cr=mix(vec3(.17,.095,.05)*(.7+.7*mot),cr,smoothstep(-.02,.055,q.z+x*.05));cr=mix(cr,vec3(.05,.03,.02),smoothstep(.115,.150,q.z-.02*x)*step(.06,x)*step(x,.42));cr=mix(cr,vec3(.05,.03,.02),smoothstep(.50,.57,x));cr=mix(cr,vec3(.07,.04,.02),smoothstep(.05,.02,length(vec2(x-.335,q.z+.045))));
vec3 bd=mix(vec3(.13,.075,.04),vec3(.46,.38,.28),smoothstep(-.12,-.04,q.z)*(1.-smoothstep(.02,.1,q.z))*(.4+.6*mot));al=mix(un>.5?br:cr,un>.5?br*1.1:bd,step(x,.055));if(q.z>.18&&x<.16){float tb=smoothstep(.4,.6,.5+.5*sin(q.z*190.));al=mix(un>.5?vec3(.16,.095,.05):vec3(.44,.36,.27),vec3(.06,.035,.02),max(tb*.55,smoothstep(.335,.352,q.z)));}ro=.75;}
#ifdef STAT
else if(mi>42.5&&ao>3.){/* ringhiera */float u=(ao*255.-1001.)*.1,h=tt*32.-4.,q=fwidth(u);if(h<.93&&h>.07&&abs(fract(u*8.)-.5)<.36&&q<.09)discard;if(q>=.09&&h<.93&&h>.07&&fract(gl_FragCoord.x*.5+gl_FragCoord.y*.25)>.3)discard;A=1.;}
else if(mi>35.5&&mi<39.5&&ao>3.){/* facciate: campate allineate al muro, persiane, porte, davanzali, intonaco vissuto */float v=ao*255.,cd=floor(v/1000.)-1.,s=(v-1000.*(cd+1.)-1.)*.1,ty=floor(cd/32.),hc=cd-ty*32.,hd=fract(sin(hc*17.31+3.)*937.7),he=fract(hd*57.3);
float h=tt*32.-4.,fw=max(max(fwidth(s)*3.,fwidth(h)),1e-4),k=1.-smoothstep(.30,1.5,fw);float bay=floor(s),x=(fract(s)-.5)*3.,fl=floor(h/3.05),y=h-fl*3.05;
#define H2(a,b) fract(sin(dot(vec2(a,b),vec2(127.1,311.7))+hc*7.7)*43758.55)
#define AB(x) clamp(.5-(x)/fw,0.,1.)
/* intonaco, intonaco scrostato, sasso e conci: fotografie vere, ogni casa con il suo ritaglio */
bool st_=ty<1.5||ty>2.5?he>.48&&he<.62||he>.90:false;vec3 RT_=normalize(vec3(N.z,0.,-N.x)+1e-6);vec2 qm=vec2(dot(w.xz,RT_.xz)+hd*71.,-w.y-hd*13.);float lw=st_?(he<.62?4.:5.):hd<.26?3.:2.,sm_=st_?.46:hd<.26?.30:.37;
vec3 x1=texture(uTW,vec3(qm*sm_,lw)).rgb/.36,x2=texture(uTW,vec3(qm.yx*.061+.31,2.)).rgb/.36,x3=textureLod(uTW,vec3(qm*vec2(.085,.022)+.7,2.),3.5).rgb/.36,xn=texture(uTV,vec3(qm*sm_,lw)).rgb;
float n1=dot(x2,vec3(.333)),n2=dot(x1,vec3(.333)),RL=1.;vec3 P_=he<.10?vec3(.600,.350,.135):he<.20?vec3(.690,.560,.370):he<.30?vec3(.740,.700,.620):he<.40?vec3(.640,.370,.310):he<.48?vec3(.470,.185,.110):he<.62?vec3(.400,.340,.265):he<.72?vec3(.700,.520,.240):he<.81?vec3(.610,.300,.155):he<.90?vec3(.450,.490,.500):vec3(.480,.415,.320);
al=mix(al,P_,.86)*(.80+.20*hd);
/* grana, colature dall'alto, scolorito dal sole, umido alla base */
al*=st_?mix(vec3(1.),mix(vec3(n2),x1,.8),.82):mix(vec3(1.),mix(vec3(n2),x1,.35),hd<.26?.62:1.);float mac=clamp(.5+(n1-1.)*1.5,0.,1.),col_=clamp((1.-dot(x3,vec3(.333)))*2.2,0.,1.);
al*=mix(.80,1.14,mac);al=mix(al,al*vec3(.60,.58,.54),col_*(st_?.25:.60)*(.35+.65*hd));al=mix(al,vec3(dot(al,vec3(.35,.5,.15)))*1.12,(st_?.10:.22)*mac);
float um=smoothstep(1.5+1.3*(1.-mac),-.2,h);al*=mix(vec3(1.),vec3(.60,.60,.55),um*.8);
{float kn=(st_?1.15:hd<.26?2.4:3.2)*k;N=normalize(N+(RT_*(xn.r*2.-1.)+vec3(0.,1.,0.)*(xn.g*2.-1.))*kn);ro=clamp(xn.b+(st_?0.:.05)-.12*um,.45,1.);A=mix(1.,.72,smoothstep(.6,-.1,h));}
if(ty>1.5&&ty<2.5){/* capannoni */al=mix(vec3(.50,.50,.48),vec3(.42,.46,.47),step(.5,hd))*(.8+.2*n1);al*=1.-.16*step(.5,fract(s*9.))*k;float bw=AB(abs(h-4.3)-.55)*AB(abs(x)-1.25);al=mix(al,vec3(.035,.045,.05),bw*.9);ro=mix(ro,.15,bw);float dr=step(.72,H2(bay,3.))*AB(abs(h-1.9)-1.9)*AB(abs(x)-1.2);al=mix(al,vec3(.16,.19,.21)*(.9+.2*step(.5,fract(h*3.))),dr);}
else if(h<23.&&ty<4.5){float r1=H2(bay,fl),r2=H2(bay+31.,fl+7.),r3=H2(bay+5.,fl+19.),g0=step(fl,.5),sd=step(2.5,ty)*step(ty,3.5);bool hotel=ty>3.5;float has=step(sd>.5?.52:.07,r1)*step(0.,fl),door=g0*step(r2,.24)*(1.-sd);
float hw=hotel?.62:.50,c0=mix(1.66,1.08,door),hh_=mix(hotel?.95:.70,1.10,door),dx=abs(x)-hw,dy=abs(y-c0)-hh_;float wi=AB(max(dx,dy))*has,fr=AB(max(dx-.13,dy-.13))*has*(1.-wi);float open=step(r3,.58),shut=step(.58,r3)*step(r3,.74)*(1.-door);if(hotel){open=0.;shut=0.;}
float pe=AB(max(abs(abs(x)-hw-.27)-.24,abs(y-c0)-hh_))*open*has*(1.-door);vec3 pc=he<.30?vec3(.040,.082,.055):he<.62?vec3(.125,.070,.036):he<.85?vec3(.20,.21,.20):vec3(.10,.13,.15);float sl_=mix(1.,.72+.42*step(.45,fract(y*13.)),k*smoothstep(.06,.015,fw));
al=mix(al,min(al*1.28,vec3(.70)),fr*k);al*=1.-.28*AB(max(abs(x)-hw-.2,abs(y-c0+hh_+.24)-.10))*has*k*(1.-door);al=mix(al,min(al*1.45,vec3(.72)),AB(max(abs(x)-hw-.16,abs(y-c0+hh_+.10)-.045))*has*k*(1.-door));
vec3 vet=mix(vec3(.012,.016,.020),vec3(.22,.21,.19),.65*step(.55,r2)*smoothstep(-.2,.5,y-c0));vet=mix(vet,vec3(.42,.41,.38),AB(min(abs(x)-.035,min(abs(abs(x)-hw+.05)-.035,abs(dy+.05)-.035)))*(1.-door)*.8);vet*=1.-.6*smoothstep(hh_-.22,hh_,y-c0);{vec3 N0=normalize(n),Tg=normalize(vec3(dFdx(s)*dFdx(w)+dFdy(s)*dFdy(w))+1e-9);vec2 vp=vec2(dot(V,Tg),V.y)/max(dot(V,N0),.22)*.17;float gx=abs(x-vp.x)-hw,gy=abs(y-c0-vp.y)-hh_;float jm=1.-AB(max(gx,gy));vet=mix(vet,al*mix(.42,.80,step(.0,y-c0-vp.y)*0.+step(y-c0-vp.y,-hh_)),jm*k);RL=1.-.0*jm;}if(door>.5)vet=pc*1.3*(.8+.4*step(.5,fract(x*4.)));if(shut>.5)vet=pc*sl_;
al=mix(al,vet,wi*k);ro=mix(ro,door+shut>.5?.52:.055,wi*k);N=normalize(mix(N,normalize(n),wi*k*.96));
if(SUN.y<.32&&door+shut<.5){float q1=fract(r1*73.1+hd*7.),q2=fract(r2*91.7+hd);vec3 ng=normalize(vec3(N.x,(q2-.25)*.34,N.z)+vec3(-N.z,0.,N.x)*(q1-.5)*.22),Rg=reflect(-V,ng);float az=dot(normalize(Rg.xz+1e-5),normalize(SUN.xz)),e_=Rg.y-SUN.y;EG=wi*mix(.35,1.,k)*smoothstep(.90,.995,az)*exp(-e_*e_*4.)*(1.-smoothstep(.22,.32,SUN.y))*(.55+.9*q2);}
al=mix(al,pc*sl_*(.72+.28*n2),pe*k);ro=mix(ro,.50,pe*k);N=normalize(mix(N,normalize(normalize(n)+vec3(0.,.55*(fract(y*13.)-.5),0.)*smoothstep(.06,.015,fw)),pe*k));al*=1.-.22*AB(max(abs(abs(x)-hw-.54)-.05,abs(y-c0)-hh_))*open*has*k;al=mix(al,al*(sd>.5?.93:.80),(1.-k)*.8);
al*=1.-.13*AB(abs(y-.03)-.05)*k*step(.5,fl)*step(.5,hd);if(L_MX.y>0.)EM+=mix(vec3(1.5,.82,.34),vec3(1.2,1.0,.72),fract(r1*31.))*wi*mix(.25,1.,k)*(1.-shut)*(1.-door)*step(.50,fract(r1*57.3+hd*13.1))*(.5+.5*fract(r1*91.));if(L_MX.y>0.&&sd<.5)EM+=vec3(1.45,.86,.42)*(1.-k)*(.10+.42*fract(hd*23.7))*step(.25,fract(hd*61.));}}
#endif
else if(mi>35.5&&mi<39.5){/* facciate: finestre con persiane, porte, marcapiano */vec2 L=mat2(.984,-.179,.179,.984)*w.xz;vec2 Ln=mat2(.984,-.179,.179,.984)*N.xz;float fu=abs(Ln.x)>abs(Ln.y)?L.y:L.x,fv=tt*32.;float bh=clamp((ao*255.-200.)/55.,0.,1.);
float a=(fract(fu/2.6)-.5)*2.6,fl=floor(fv/3.1),b=fv-fl*3.1-1.75;float fw=max(fwidth(fu),fwidth(fv));float k=1.-smoothstep(.25,1.3,fw);float hs=fract(sin(floor(fu/2.6)*7.1+fl*31.7+bh*9.)*917.3);
#define A2(x) clamp(.5-(x)/max(fw,1e-3),0.,1.)
float hw_=fl<.5?.62:.46,wi=A2(max(abs(a)-hw_,abs(b+(fl<.5?.35:0.))-(fl<.5?1.15:.72))),fr_=A2(max(abs(a)-hw_-.12,abs(b+(fl<.5?.35:0.))-(fl<.5?1.27:.84)))*(1.-wi),pe=fl<.5?0.:A2(max(abs(abs(a)-.80)-.24,abs(b)-.74))*step(.22,bh);
vec3 ps=bh<.45?vec3(.035,.085,.055):bh<.75?vec3(.13,.065,.03):vec3(.09,.13,.16);al*=(.86+.22*fract(bh*7.3))*(1.-.18*smoothstep(1.2,0.,fv))*(.94+.12*sin(fu*1.7+fv*.9));al=mix(al,al*1.22,fr_*k);al=mix(al,ps*(.8+.4*step(.5,fract(b*7.))),pe*k);al=mix(al,hs<.12?ps:vec3(.018,.024,.030),wi*k);ro=mix(ro,.12,wi*k*step(.12,hs));if(L_MX.y>0.)EM+=mix(vec3(1.5,.82,.34),vec3(1.2,1.0,.72),fract(hs*31.))*wi*k*step(.12,hs)*step(.52,fract(hs*57.3+bh*13.1))*(.5+.5*fract(hs*91.));al=mix(al,al*.80,(1.-k)*.55);al*=1.-.25*A2(abs(fv-3.05)-.07)*k;}
else if(mi>22.5&&mi<23.5){float g=fract(sin(floor(lp.y*40.+lp.x*3.)*12.9)*437.);al*=.65+.6*g;ro=.85;}
if(n.y>.6&&(mi>40.5&&mi<41.5||mi>28.5&&mi<29.5||mi>18.5&&mi<19.5)&&uFree<.5){float a1=dot(texture(uTA,vec3(w.xz*.017,5.)).rgb,vec3(1.6)),a2=dot(texture(uTA,vec3(w.xz*.13,1.)).rgb,vec3(1.6));al=mix(al,mi>40.5?vec3(.27,.275,.27):vec3(.31,.27,.225),.85)*clamp(.42+.40*a1+.24*a2,.45,1.15);ro=.85;}
if(dt.x>8.5){vec3 q=lp*.35;vec3 b=pow(abs(N),vec3(3.));b/=b.x+b.y+b.z;vec4 t=texture(uTA,vec3(q.zy,uRk))*b.x+texture(uTA,vec3(q.xz,uRk))*b.y+texture(uTA,vec3(q.xy,uRk))*b.z;al=uRk>3.?mix(vec3(dot(t.rgb,vec3(.33))),t.rgb,.18)*col*vec3(2.05,1.85,1.55):t.rgb*col;vec2 x=texture(uTN,vec3(q.zy,uRk)).rg-.5,y=texture(uTN,vec3(q.xz,uRk)).rg-.5,z=texture(uTN,vec3(q.xy,uRk)).rg-.5;N=normalize(N+(vec3(0.,x.y,x.x)*b.x+vec3(y.x,0.,y.y)*b.y+vec3(z.x,z.y,0.)*b.z)*2.2);}
else if(dt.x>7.5){/* coppi */vec3 rt_=normalize(vec3(N.z,0.,-N.x)+1e-6),us_=normalize(cross(N,rt_));if(us_.y<0.)us_=-us_;float hr=fract(ao*255.*.137),h2_=fract(hr*7.31+.17),h3_=fract(hr*23.7+.4),ly=h3_<.62?0.:1.,sc_=ly<.5?.31:.19;
vec2 qt=vec2(dot(lp.xz,rt_.xz)+hr*37.,-(lp.y/max(.18,us_.y)+hr*19.))*sc_;vec3 t1=texture(uTW,vec3(qt,ly)).rgb/.36,tn_=texture(uTV,vec3(qt,ly)).rgb,t2=texture(uTW,vec3(qt*.113+.37,2.)).rgb/.36,t4=texture(uTW,vec3(qt.yx*.31+.13,2.)).rgb/.36;
vec3 rc=h2_<.22?vec3(.470,.225,.105):h2_<.40?vec3(.370,.140,.085):h2_<.56?vec3(.235,.145,.100):h2_<.74?vec3(.510,.345,.200):h2_<.88?vec3(.430,.190,.110):vec3(.330,.265,.210);
float lt=dot(t1,vec3(.333)),m1=dot(t2,vec3(.333)),m2=dot(t4,vec3(.333)),fq=max(fwidth(qt.x),fwidth(qt.y));al=mix(al,rc,.86)*mix(vec3(lt),t1,.42)*clamp(.45+.55*m1,.6,1.3);
/* licheni chiari e sporco scuro a chiazze */float li=smoothstep(1.06,1.22,m2)*smoothstep(.7,1.3,lt);al=mix(al,vec3(.40,.385,.30),li*.38);al=mix(al,al*vec3(.46,.45,.42),smoothstep(.97,.80,m2)*.60);
N=normalize(N+(rt_*(tn_.r*2.-1.)+us_*(tn_.g*2.-1.))*1.05*(1.-smoothstep(.02,.16,fq)));ro=clamp(tn_.b-.06,.5,1.);A*=mix(1.,clamp(.45+.6*lt,.45,1.),.6);al*=.92;}
#else
if(dt.z>0.){vec3 q=lp*dt.y;vec3 g=normalize(ln),b=pow(abs(g),vec3(4.));b/=b.x+b.y+b.z;float fd=1.-smoothstep(1.2,5.,length(uCam-w));float h=.5;vec2 k=vec2(0.);if(fd>0.){vec2 uq=b.x>b.y&&b.x>b.z?q.zy:b.y>b.z?q.xz:q.xy;vec3 x=textureGrad(uFN,vec3(uq,dt.x),dFdx(q).xy+dFdx(q).zz,dFdy(q).xy+dFdy(q).zz).rgb;h=x.b;k=x.rg-.5;if(dt.x<7.5&&dt.z>.45&&abs(dt.x-3.)>.5){vec2 u2=uq.yx*.19+.37;vec3 y=textureGrad(uFN,vec3(u2,2.),(dFdx(q).xy+dFdx(q).zz)*.19,(dFdy(q).xy+dFdy(q).zz)*.19).rgb,z=textureGrad(uFN,vec3(u2*.41+.2,5.),(dFdx(q).xy+dFdx(q).zz)*.08,(dFdy(q).xy+dFdy(q).zz)*.08).rgb;k+=(y.rg-.5)*.13+(z.rg-.5)*.13;al*=mix(1.,.70+.34*y.b+.28*z.b,.42);ro=clamp(ro+(.5-z.b)*.22,.06,1.);}}
ro=clamp(ro+(.5-h)*.30*fd*min(dt.z,1.),.06,1.);vec3 T=normalize(cross(N,abs(N.y)>.9?vec3(1,0,0):vec3(0,1,0))),B=cross(N,T);N=normalize(N+(T*k.x+B*k.y)*dt.z*fd);al*=mix(1.,.62+.76*h,fd*min(dt.z,1.));A*=mix(1.,.75+.4*h,fd);}
#endif
vec3 R=reflect(-V,N);float NV=max(dot(N,V),.02),NL=dot(N,SUN),a=ro*ro;vec3 f0=mix(vec3(.04),al,me);vec3 H=normalize(V+SUN);
float sh=NL>-.1?shd(w+normalize(n)*(uPart>7.5?.022:.0085)*(1.+1.2*(1.-max(NL,0.)))):0.;if(uPart>2.5&&uPart<3.5&&mi>8.5&&mi<9.5)sh=.85;
#ifdef STAT
{sh=NL>-.1?mix(smoothstep(.04,.9,SB(w.xz,1.).z),1.,uFree)*WSH(w+normalize(n)*.30):0.;}
if(uSe.x>0.&&uFree<.5){float s=snowA(w.y)*smoothstep(.52,.80,normalize(n).y);al=mix(al,vec3(.76,.80,.86),s*.94);ro=mix(ro,.9,s);me*=1.-s;}
#endif
vec3 F=F_(max(dot(V,H),0.),f0);vec3 c=SC*max(NL,0.)*sh*(al*(1.-me)*(1.-F.x*.8)+F*min(D_(max(dot(N,H),0.),a),40.)*V_(max(NL,0.),NV,a));
vec3 am=amb(N);c+=al*(1.-me)*am*A*.95+al*al*A*.10;
vec3 Fe=f0+(max(vec3(1.-ro),f0)-f0)*pow(1.-NV,5.);float so=clamp(pow(NV+A,exp2(-10.*ro-1.))-1.+A,0.,1.);c+=env(R,ro)*Fe*so*mix(1.,.55+.45*sh,.5);
/* tessuto: velluto ai bordi e luce che filtra */c+=(1.-me)*pr.z*al*(am*A*pow(1.-NV,3.)*1.6+SC*sh*pow(clamp(1.-NV,0.,1.),4.)*max(NL+.3,0.)*.35);
#ifdef STAT
if(L_MX.y>0.){if(mi>21.5&&mi<22.5)EM+=vec3(1.5,.82,.34)*step(.35,fract(sin(dot(floor(w/2.4),vec3(12.9,3.7,7.1)))*437.5))*.8;c+=EM*L_MX.y*.55;}c+=SC*vec3(1.05,.86,.62)*EG*5.*(.15+.85*sh);
c=fog(c+uGl*al,w);
#else
if(uPart>5.5&&uPart<6.5&&mi>16.5&&!(mi>41.5&&mi<43.5)){float bk=max(dot(-n,SUN),0.);c+=al*al*SC*(.55*bk+.10)*A*1.5+al*am*.22*A;}c+=uGl*al;
#endif
o=enc(c);
#ifdef STAT
if(uFd>0.)o.a=smoothstep(uFd,uFd*.86,distance(w,uCam));
#endif
}`;
const PV=`uniform float uTk;uniform float uPart;layout(location=0)in vec3 a0;vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec3 e;uniform mat4 uM;uniform vec3 uS;uniform vec4 uMC[${NM}],uMP[${NM}],uMD[${NM}];uniform mat4 uK0,uK1;uniform vec4 uBd;uniform vec4 uKw;uniform vec4 uFl;
uniform vec4 uSpn,uHg;uniform vec2 uShl,uHt;
mat3 rA(vec3 a){float c=cos(a.x),s=sin(a.x),d=cos(a.y),t=sin(a.y),e=cos(a.z),f=sin(a.z);return mat3(c,0.,-s,0.,1.,0.,s,0.,c)*mat3(1.,0.,0.,0.,d,t,0.,-t,d)*mat3(e,f,0.,-f,e,0.,0.,0.,1.);}
void bn(inout vec3 p,inout vec3 m,float y0,float z0,float A,float k){float a=-A*k,c=cos(a),s=sin(a);vec2 d=vec2(p.y-y0,p.z-z0);p.yz=vec2(y0,z0)+vec2(c*d.x-s*d.y,s*d.x+c*d.y);m.yz=vec2(c*m.y-s*m.z,s*m.y+c*m.z);}
vec3 rq(vec3 v,vec3 k,float a){float c=cos(a),s=sin(a);return v*c+cross(k,v)*s+k*dot(k,v)*(1.-c);}
/* dita articolate: ogni dito ha le sue nocche. q: coordinata del dito (0..180) o peso del pollice (190..255) */
void hnd(inout vec3 p,inout vec3 m,float q){float th=clamp((q-190.)/65.,0.,1.),u=q>185.?0.:clamp(q/60.,0.,3.),fr=fract(u);int i=int(u),j=min(i+1,3);
const vec4 Y=vec4(.0765,.0801,.0770,.0693),Z=vec4(.0004,.0027,.0014,-.0023),L1=vec4(.0346,.0380,.0346,.0274),L2=vec4(.0209,.0235,.0222,.0167),FA=vec4(-.050,-.004,.040,.105);
#define V4(v) mix(v[i],v[j],fr)
float cu=V4(uHg),y0=V4(Y),z0=V4(Z),y1=y0+V4(L1),y2=y1+V4(L2),y=p.y,f=1.-th;
p.x-=V4(FA)*max(y-y0,0.)*clamp(cu,0.,1.)*.85*f;
bn(p,m,y2,z0,cu*.90,smoothstep(y2-.006,y2+.006,y)*f);bn(p,m,y1,z0,cu*1.70,smoothstep(y1-.0085,y1+.0085,y)*f);bn(p,m,y0,z0,cu*1.18,smoothstep(y0-.013,y0+.009,y)*f);
if(th>0.){/* pollice: tre giunti che chiudono verso il palmo */const vec3 K=vec3(-.638,-.260,-.725);float t=uHt.x,a=t*.85*smoothstep(.058,.072,y)*th;p=rq(p-vec3(-.0540,.0648,-.0185),K,a)+vec3(-.0540,.0648,-.0185);m=rq(m,K,a);a=t*.62*smoothstep(.030,.048,y)*th;p=rq(p-vec3(-.0405,.0396,-.0153),K,a)+vec3(-.0405,.0396,-.0153);m=rq(m,K,a);a=t*.42*th*th;p=rq(p-vec3(-.0144,.0144,-.0108),K,a)+vec3(-.0144,.0144,-.0108);m=rq(m,K,a);}}
out vec3 w,n,lp,ln,col,pr;flat out vec3 dt;flat out float miI;out float ao,tt;void main(){a=a0;if(uTk>.001&&uPart>2.5&&uPart<3.5){float j_=smoothstep(.5590,.5550,a.y)*smoothstep(.050,-.002,a.z)*smoothstep(.485,.515,a.y);a.y-=.0125*uTk*j_;a.z+=.0035*uTk*j_;float up_=smoothstep(.5590,.5605,a.y)*smoothstep(.575,.566,a.y)*step(a.z,.0);a.y+=.0022*uTk*up_;}tt=e.z/255.;vec3 p=a*uS.x;vec3 m=b;if(uSpn.w>.5){float s_=smoothstep(-.02,.34,p.y);float sd_=smoothstep(.085,.175,abs(p.x))*smoothstep(.22,.37,p.y);p.y+=(p.x<0.?uShl.x:uShl.y)*sd_;p-=vec3(0.,.06,.06);mat3 R_=rA(uSpn.xyz*s_);p=R_*p+vec3(0.,.06,.06);m=R_*m;}if(uHt.y>.5)hnd(p,m,e.z);
if(uKw.x>0.){float t=e.z/255.;float k=smoothstep(uKw.y-uKw.z,uKw.y+uKw.z,t);float en=smoothstep(0.,.12,t)*smoothstep(1.,.88,t);float f=sin(t*34.-uFl.y*31.+p.x*50.)*sin(p.y*61.+uFl.y*23.)+.6*sin(t*71.+p.z*80.-uFl.y*47.);p+=b*f*uFl.x*en*(.6+.8*clamp(b.z*uFl.z,-.4,1.));if(uKw.w>.5)p+=b*(uKw.w<1.5?.0125*smoothstep(.12,.33,t):-.0085*smoothstep(.36,.27,t));m=normalize(b+.9*vec3(cos(p.y*61.+uFl.y*23.),cos(t*34.-uFl.y*31.),sin(t*71.-uFl.y*47.))*uFl.x*70.*en);p=mix((uK0*vec4(p,1.)).xyz,(uK1*vec4(p,1.)).xyz,k);m=mix(mat3(uK0)*m,mat3(uK1)*m,k);}
if(uBd.x>1.5){float k=smoothstep(1.35,1.6,p.y)*smoothstep(.13,.21,p.x);p.x+=k*(p.y-1.35)*uBd.y;}else if(uBd.x>.5){float x=abs(p.x),k=max(x-.05,0.);p.y+=k*uBd.y+k*k*uBd.z;p.x-=sign(p.x)*k*abs(uBd.y)*abs(uBd.y)*.35;p.z+=k*k*uBd.w;m=normalize(m+vec3(-sign(p.x)*(uBd.y+2.*k*uBd.z)*m.y,0.,0.)*step(.05,x));}
w=(uM*vec4(p,1.)).xyz;n=mat3(uM)*m;lp=a*uS.x;ln=b;int i=int(e.y+.5);miI=e.y;col=uMC[i].rgb;pr=uMP[i].xyz;dt=uMD[i].xyz;ao=e.x/255.;gl_Position=PJ(w);}`;
P.pbr=prog(PV,PF());P.stat=prog(PV,PF(),'#define STAT\n');P.shd=prog(PV,`out vec4 o;void main(){o=vec4(1.);}`);
P.pan=prog(`uniform mat4 uM;out vec2 q;out vec3 w,n;void main(){int c=gl_VertexID/6,k=gl_VertexID%6;vec2 p=(vec2(c%16,c/16)+vec2(k==1||k>3,k==2||k==3||k==5))/vec2(16.,10.);q=p;w=(uM*vec4(p.x-.5,0.,p.y-.5,1.)).xyz;n=normalize(uM[1].xyz);gl_Position=PJ(mix(uCam,w,1.-min(.015,.010/max(length(w-uCam),.05))));}`,CSKY+`in vec2 q;in vec3 w,n;out vec4 o;uniform sampler2D uAr,uCd;uniform vec4 uNd[7];uniform vec4 uSz;uniform float uHe;
void main(){vec3 V=normalize(uCam-w),N=normalize(n);if(dot(V,N)<.02)discard;vec3 L=amb(N)*.9+SC*max(dot(N,SUN),0.)*.45;vec3 c;float gz=0.;vec3 G=N;
if(uSz.z<.5){vec4 t=texture(uAr,q);if(t.a<.5)discard;c=pow(t.rgb,vec3(2.2));vec2 p=(q-.5)*uSz.xy*vec2(1.,-1.);float e=fwidth(p.y)*.9+1e-5;
for(int i=0;i<7;i++){vec2 d=p-uNd[i].xy;float R=uNd[i].z;if(dot(d,d)>R*R)continue;gz=1.;G=normalize(N+vec3(d.x,d.y,0.)/R*.16);vec2 u=vec2(sin(uNd[i].w),cos(uNd[i].w)),r=vec2(dot(d,vec2(u.y,-u.x)),dot(d,u));float ln=i==6?R*.50:i==1?R*.80:R*.76,h=i==6?R*.060:R*.034;float k=max(abs(r.x)-h*(1.-clamp(r.y/ln,0.,1.)*.7),max(r.y-ln,-r.y-R*.20));
/* ombra della lancetta e lancetta */c*=1.-.55*smoothstep(e*2.5,-e,k+R*.0-.0012);c=mix(c,i==4?vec3(.9,.9,.86):vec3(.92,.90,.84),smoothstep(e,-e,k));c=mix(c,vec3(.02),smoothstep(e,-e,length(d)-R*.10));}}
else{vec2 p=q*2.-1.;p.y=-p.y;float r=length(p);if(r>.98)discard;float lo=asin(clamp(p.x/.98,-1.,1.))/6.2831853*.62;c=pow(texture(uCd,vec2(uHe+lo,.5-p.y*.72)).rgb,vec3(2.2));if(abs(p.y)>.66)c=p.y>0.?vec3(.02,.10,.16):vec3(.01);c=mix(c,vec3(.85,.20,.02),smoothstep(.035,.015,abs(p.x))*step(-.62,p.y));c*=sqrt(max(0.,1.-r*r))*.85+.2;gz=1.;G=normalize(N+vec3(p.x,p.y,0.)*.9);}
c*=L*1.35;vec3 Rf=reflect(-V,G);float F=.035+.965*pow(1.-max(dot(G,V),0.),5.);c+=gz*env(Rf,.05)*F*.75+gz*SC*pow(max(dot(G,normalize(V+SUN)),0.),700.)*1.6;o=enc(c);}`);
P.gls=prog(`layout(location=0)in vec3 a;layout(location=1)in vec3 b;uniform mat4 uM;out vec3 w,n;void main(){w=(uM*vec4(a,1.)).xyz;n=mat3(uM)*b;gl_Position=PJ(w);}`,CSKY+`in vec3 w,n;out vec4 o;void main(){vec3 V=normalize(uCam-w),N=normalize(n);if(dot(N,V)<0.)N=-N;float F=.04+.96*pow(1.-max(dot(N,V),0.),5.);vec3 c=env(reflect(-V,N),.03)*F*.8+SC*pow(max(dot(N,normalize(V+SUN)),0.),900.)*2.;float a=clamp(.24+F*.55,0.,.85);vec3 e=enc(c+vec3(.020,.016,.012)*AUN*.5).rgb;o=vec4(e*a*1.0,a);}`);
P.scr=prog(`uniform mat4 uM;uniform vec4 uR;out vec2 q;out vec3 w,n;void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1);q=mix(uR.xy,uR.zw,p);w=(uM*vec4(p.x-.5,0.,p.y-.5,1.)).xyz;n=normalize(uM[1].xyz);gl_Position=PJ(mix(uCam,w,.98));}`,CSKY+`in vec2 q;in vec3 w,n;out vec4 o;uniform sampler2D uI;uniform float uE;void main(){vec3 V=normalize(uCam-w),N=normalize(n);vec3 t=pow(texture(uI,q).rgb,vec3(2.2));float F=.04+.96*pow(1.-max(dot(N,V),0.),5.);vec3 c=t*uE+env(reflect(-V,N),.05)*F*.9;vec3 H=normalize(V+SUN);c+=SC*pow(max(dot(N,H),0.),900.)*3.;o=enc(c);}`);
/* vela */
P.wing=prog(`layout(location=0)in vec4 a;/* u -1..1, corda, contorno 0..1, spessore */uniform mat4 uM;uniform vec4 uBr;/* freno s, d, chiusura s, d */uniform vec3 uRp;uniform float uCell;out vec3 w;out vec4 q;out vec3 n0;out float cr;
vec3 P0(float u,float c,float th){float an=u*1.12,ch=2.75*sqrt(max(.02,1.-pow(abs(u),2.6)*.93));float cell=abs(sin((u*.5+.5)*uCell*PI));float puff=sqrt(cell+.0001);th*=mix(.88+.16*puff,.70+.42*puff,smoothstep(.55,.02,c));
float t=uT;float rip=sin(u*23.+c*9.-t*19.)*sin(c*21.-t*27.+u*5.)*uRp.x*smoothstep(.15,1.,c)+sin(u*61.-t*33.)*uRp.x*.5*smoothstep(.75,1.,c);th+=(rip*.013+sin(t*5.+u*7.)*.0035*uRp.y)*(th<0.?1.3:1.);
float r=5.05+th*ch,sg=u<0.?0.:1.;vec3 p=vec3(sin(an)*r*1.03,2.35+cos(an)*r,-.95+(c-.28)*ch+pow(abs(u),2.4)*.38);
float b=mix(uBr.x,uBr.y,smoothstep(-.22,.22,u));float k=smoothstep(.60,1.,c)*smoothstep(1.02,.7,abs(u));p.y-=k*k*b*.62;p.z-=k*b*.16;
float co=u<0.?uBr.z:uBr.w;if(co>.001){float x0=1.-co*.95,x=max(abs(u)-x0,0.);float g=smoothstep(0.,.30,x);float s=u<0.?-1.:1.;p.y-=g*(1.5+x*2.2)*co+x*2.;p.x-=s*(g*.55+x*1.6);p.z+=g*(.55+c*.5)+sin(t*21.+u*30.+c*8.)*.10*g;p.y+=sin(t*26.+c*14.+u*17.)*.09*g;}
return p;}
void main(){float u=a.x,c=a.y;vec3 p=P0(u,c,a.w);float e=.004;vec3 du=P0(min(u+e,1.),c,a.w)-P0(max(u-e,-1.),c,a.w);n0=vec3(0.);w=(uM*vec4(p,1.)).xyz;q=vec4(u,c,a.z,a.w);cr=u<0.?uBr.z:uBr.w;gl_Position=PJ(w);}`,CSKY+
`in vec3 w;in vec4 q;in vec3 n0;in float cr;out vec4 o;uniform sampler2DArray uFN;uniform float uCell;uniform sampler2D uTx;uniform float uDes;uniform vec3 uC1,uC2,uC3;
void main(){vec3 V=normalize(uCam-w);vec3 N=normalize(cross(dFdx(w),dFdy(w)));if(dot(N,V)<0.)N=-N;float u=q.x,c=q.y,au=abs(u);bool top=q.z<.5;float ce=(u*.5+.5)*uCell,fc=fract(ce),rib=min(fc,1.-fc);float fw=fwidth(ce);
/* rigonfiamento dei cassoni: normale analitica lungo l'apertura */
float bul=(fc-.5)*mix(1.05,1.75,smoothstep(.6,.05,c));vec3 S=normalize(dFdx(w)*dFdx(u)+dFdy(w)*dFdy(u)+1e-7);N=normalize(N+S*bul*(top?1.:.8)*(1.-smoothstep(.4,1.2,fw)));
float k=c+au*.95+ (top?0.:.12);vec3 al=k<.50?uC1:k<.60?uC2:k<.655?vec3(.86):k<1.42?vec3(.80,.80,.78):k<1.50?uC2:uC1;if(!top)al=k<.50?uC1*.9:k<1.28?vec3(.78,.78,.76):uC2;
vec3 W0=vec3(.80,.81,.82);float dbl=0.;
if(uDes>.5&&uDes<1.5){al=W0;float b=max(smoothstep(.012,.0,abs(au-.40)-.055),smoothstep(.012,.0,abs(au-.53)-.032));al=mix(al,vec3(.075,.135,.19),b);al=mix(al,vec3(.05,.33,.52),smoothstep(.93,.95,au));}
else if(uDes<2.5&&uDes>1.5){al=vec3(.44,.66,.018);al=mix(al,vec3(.02,.30,.10),max(smoothstep(.012,.0,abs(au-.56)-.030),smoothstep(.012,.0,abs(au-.47)-.012))*step(c,.55));if(c<.10)al=vec3(.05,.055,.05);}
else if(uDes<3.5&&uDes>2.5){float z=c-(.30+.34*au*au)-(top?0.:.06);al=z>0.?vec3(.47,.68,.022):vec3(.80,.235,.018);al=mix(al,W0,smoothstep(.034,.026,abs(z+.03)));al=mix(al,vec3(.02,.025,.05),smoothstep(.017,.011,abs(z-.018)));}
else if(uDes>3.5){al=mix(W0,vec3(.045,.40,.62),smoothstep(-.05,.95,u));al=mix(al,vec3(.62,.05,.03),smoothstep(.008,.0,abs(c-.80)-.012)*.9);}
{float tp=((u<0.?-1.:1.)*(u-(u<0.?-.735:.735)))*(u<0.?-1.:1.)/.25+.5,tq=top?(c-.50)/.135:1.-(c-.36)/.135;vec2 gx=vec2(dFdx(tp),dFdx(tq)*.5),gy=vec2(dFdy(tp),dFdy(tq)*.5);if(tp>0.&&tp<1.&&tq>0.&&tq<1.)al=mix(al,vec3(.012,.020,.04),textureGrad(uTx,vec2(tp,tq*.5),gx,gy).r);}
al*=.955+.09*fract(sin(floor(ce)*12.9898)*43758.5);
{/* lettere tagliate e cucite: seguono il gonfiarsi dei cassoni, doppio strato, bordo impunturato */float pf=1.-smoothstep(.25,.9,fw);float bl_=1.-pow(abs(fc*2.-1.),2.);float tu=u/.94+.5-sin(fc*6.2832)*.0030*pf,tv=(top?(c-.375)/.47:1.-(c-.355)/.47)+(bl_-.6)*.030*pf*(top?1.:-1.);vec2 gx=vec2(dFdx(u/.94),dFdx(c/.47)*.5),gy=vec2(dFdy(u/.94),dFdy(c/.47)*.5);if(tu>0.&&tu<1.&&tv>0.&&tv<1.){float t0=textureGrad(uTx,vec2(tu,tv*.5),gx,gy).r;float tb=textureLod(uTx,vec2(tu,tv*.5),4.6).r,tc_=textureLod(uTx,vec2(tu,tv*.5),3.).r;float ed=1.-abs(tc_*2.-1.);float cv=fract(sin(floor(ce)*7.7)*913.3);vec3 ink=vec3(.022,.040,.105)*(.80+.45*cv)*(.85+.35*bl_*pf);al=mix(al,ink,t0);dbl=t0;float df=1.-smoothstep(6.,26.,length(uCam-w));al*=1.-.34*smoothstep(.62,.95,ed)*df;al=mix(al,al*1.9+.03,smoothstep(.80,.98,1.-abs(tb*2.-1.4))*step(.5,fract(c*170.+u*210.))*df*.35);}}
if(c<.035)al=vec3(.03);float intake=(!top&&c<.05&&c>.006&&au<.86&&rib>.07)?1.:0.;
float seam=smoothstep(.02+fw,.0+fw*.25,rib);seam=max(seam,smoothstep(.006,.002,abs(c-.985))*.8);if(top)seam=max(seam,smoothstep(.004,.001,abs(c-.12))*.6);
float dst=length(uCam-w),fd=1.-smoothstep(3.,16.,dst);vec2 fuv=vec2(u*5.6,c*2.6);vec3 fb=texture(uFN,vec3(fuv*9.,0.)).rgb;al*=mix(1.,.85+.3*fb.b,fd);
/* grinze vicino a nervature e bordo d'uscita */float wr=sin(c*150.+sin(ce*6.28)*2.)*smoothstep(.22,.0,rib)*.10+sin(ce*37.+c*30.)*.05*smoothstep(.8,1.,c);N=normalize(N+cross(N,S)*wr);
float NL=dot(N,SUN),NV=max(dot(N,V),.02);vec3 R=reflect(-V,N),H=normalize(V+SUN);
vec3 am=amb(N);float ins=1.;/* luce che attraversa i due strati: nervature e rinforzi in ombra */
float ribS=1.-.42*smoothstep(.10,.0,rib)-.22*smoothstep(.055,.03,abs(fc-.5))*step(c,.55);float tr=(top?.30:.62)*ribS*(1.-.5*smoothstep(.09,.05,abs(c-.10)))*(1.-.30*dbl);
vec3 tc=pow(max(al,.02),vec3(1.35))*(1.+1.6*dbl);vec3 c1=al*(am*.9+SC*max(NL,0.)*.86)+tc*SC*max(-NL,0.)*tr*1.15+tc*amb(-N)*.28;
float a=.16;c1+=SC*max(NL,0.)*min(D_(max(dot(N,H),0.),a),20.)*.035;c1+=env(R,.42)*(.035+.35*pow(1.-NV,5.));
c1*=1.-.38*seam;c1=mix(c1,vec3(.012,.012,.015)+al*.03,intake);if(cr>.02&&au>1.-cr*.95)c1*=.8;
o=enc(dst>60.?fog(c1,w):c1);}`);
/* cordini, fettucce, scie d'aria: nastri illuminati come cilindri */
P.line=prog(`layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec3 k;layout(location=3)in vec4 e;uniform vec2 uPx;out vec4 c;out float s;out vec3 tw,ww;
void main(){tw=normalize(b-a+1e-7);ww=k.x<.5?a:b;vec4 p=PJ(a),q=PJ(b);float nr=.02;if(uFe.x>0.){if(p.z>1e3*p.w||q.z>1e3*q.w){gl_Position=vec4(0,0,2,1);return;}}else{if(p.w<nr&&q.w<nr){gl_Position=vec4(0,0,2,1);return;}if(p.w<nr)p=mix(p,q,(nr-p.w)/(q.w-p.w));if(q.w<nr)q=mix(q,p,(nr-q.w)/(p.w-q.w));}
vec2 d=normalize((q.xy/q.w-p.xy/p.w)/uPx+1e-5);vec4 r=k.x<.5?p:q;float wd=k.z/r.w/uPx.y*(uFe.x>0.?uFe.x*uFe.y*1.15:length(vec3(uVP[0][1],uVP[1][1],uVP[2][1])));float al=min(1.,wd/.6);wd=max(wd,.6);r.xy+=vec2(-d.y,d.x)*k.y*(wd+.5)*uPx*r.w;s=k.y*(wd+.5)/wd;c=vec4(e.rgb,e.a*al);gl_Position=r;}`,
`in vec4 c;in float s;in vec3 tw,ww;out vec4 o;uniform float uLit;void main(){float a=smoothstep(1.,.55,abs(s)*.9);vec3 col=c.rgb;if(uLit>.5){vec3 V=normalize(uCam-ww);vec3 X=normalize(cross(tw,V)),Y=cross(X,tw);float x=clamp(s,-.98,.98);vec3 N=normalize(X*x+Y*sqrt(1.-x*x)*sign(dot(Y,V)+1e-5));float nl=max(dot(N,SUN),0.);vec3 H=normalize(V+SUN);col=c.rgb*(amb(N)+SC*nl)+SC*.05*pow(max(dot(N,H),0.),40.);}o=vec4(enc(col).rgb,c.a*a);}`);
/* deltaplano: tela tesa sulle stecche, colorata per fasce parallele al bordo d'attacco; controluce la luce passa */
P.dsail=prog(`layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec3 t;uniform mat4 uM;uniform vec4 uFx;out vec3 w,n,q;void main(){vec3 p=a;float u=abs(t.x),te=smoothstep(.55,1.,t.y);p.y+=uFx.x*u*u*(1.+t.y*.4)+te*sin(uT*31.+t.x*37.)*.006*uFx.y*(.3+u)+te*t.x*uFx.z*.05;w=(uM*vec4(p,1.)).xyz;n=mat3(uM)*b;q=t;gl_Position=PJ(w);}`,
`in vec3 w,n,q;out vec4 o;uniform float uDe;uniform sampler2D uNz;
#define B_(x,a) smoothstep(a-e,a+e,x)
void main(){vec3 V=normalize(uCam-w),N=normalize(n);float a=abs(q.x),c=q.y,e=max(fwidth(c)*.7,.0012),ea=max(fwidth(a)*.7,.0006);bool top=q.z>.5;vec3 W=vec3(.78,.785,.77),k=W;
if(uDe<.5){k=vec3(.50,.012,.010);k=mix(k,vec3(.36,.008,.010),B_(c,.115)*(1.-B_(c,.155)));k=mix(k,vec3(.68,.085,.010),B_(c,.215));k=mix(k,vec3(.78,.215,.014),B_(c,.285));k=mix(k,vec3(.82,.42,.030),B_(c,.355));k=mix(k,vec3(.74,.62,.060),B_(c,.425));k=mix(k,vec3(.30,.44,.050),B_(c,.485));k=mix(k,vec3(.040,.150,.040),B_(c,.530));k=mix(k,vec3(.010,.020,.090),B_(c,.570));k=mix(k,W,B_(c,.620));}
else if(uDe<1.5){vec3 O=vec3(.80,.105,.012),K=vec3(.012,.012,.014);k=O;float f1=c-(.345-.30*a),t1=.085*smoothstep(.66,.05,a);k=mix(k,K,smoothstep(e,-e,abs(f1)-t1)*step(a,.66));float f2=c-(.16+1.05*(a-.30)*(a-.30)+.10*a),t2=.050+.10*smoothstep(.55,.95,a);k=mix(k,K,smoothstep(e,-e,abs(f2)-t2)*smoothstep(.22,.30,a));k=mix(k,W,B_(c,.80));}
else{k=vec3(.62,.63,.64);k=mix(k,vec3(.010,.022,.36),B_(c,.045));k=mix(k,W,B_(c,.50-.16*a*a));}
k*=.94+.10*texture(uNz,vec2(q.x*1.3,c*.7)).r;
/* stecche, cuciture dei teli, fine della doppia superficie */float bt=abs(fract(a*9.5)-.5)*2.,bw=fwidth(a)*9.5*2.;float ln=smoothstep(1.-.055-bw,1.-.02,bt)*min(1.,.11/max(bw,.02));k*=1.-ln*(top?.22:.42);float s2=abs(c-.30),s3=abs(c-.66);k*=1.-.20*smoothstep(.004+e,.002,s2)-.12*smoothstep(.004+e,.002,s3);if(!top)k*=1.-.35*smoothstep(.006+e,.003,abs(c-.735))*step(a,.9);k*=1.-.25*smoothstep(.975,.99,c);
float dbl=c<.735?1.:0.;bool fr=dot(N,V)>0.;vec3 Nv=fr?N:-N;float nl=dot(Nv,SUN);vec3 sat=k*k*1.15+k*.12;vec3 col=k*(amb(Nv)+SC*max(nl,0.));col+=sat*SC*max(-nl,0.)*mix(.62,.26,dbl)+sat*amb(-Nv)*mix(.55,.22,dbl);
vec3 H=normalize(V+SUN);col+=SC*D_(max(dot(Nv,H),0.),.42)*.018*max(nl,0.)+skyB(reflect(-V,Nv))*pow(1.-max(dot(Nv,V),0.),5.)*.10;o=enc(col);}`);
/* alberi: rete vicina, atlante e impostori */
const TV=`layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec3 t;`,TI=`layout(location=3)in vec4 i;layout(location=4)in vec4 j;`;
const TL=`vec3 leafLit(vec3 al,vec3 N,float ao,vec3 V,float th,float sh){float nl=dot(N,SUN);float wrap=clamp(nl*.7+.3,0.,1.);vec3 c=al*(amb(N)*ao*1.05+SC*wrap*wrap*ao*1.0*sh);c+=al*vec3(1.35,1.35,.45)*SC*pow(max(dot(-V,SUN),0.),3.)*.42*th*ao*sh+al*vec3(1.2,1.25,.5)*SC*max(-nl,0.)*.14*th*ao;vec3 hv=normalize(V+SUN);float ns=max(dot(N,hv),0.);c+=SC*ns*ns*ns*ns*ns*ns*.030*max(nl,0.)*ao*sh*th;return c;}
vec3 seas(vec3 k,float h,vec3 N,float y,float ao){float br=h>-.5&&h<.9995?1.:0.;float l=dot(k,vec3(.35,.5,.15));
if(br>0.){if(uSe.z>0.){float q=fract(h*7.31);vec3 t=q<.38?vec3(3.1,1.55,.30):q<.72?vec3(2.75,2.05,.34):q<.88?vec3(2.9,.95,.26):vec3(1.5,1.7,.55);k=mix(k,l*t*1.15,.90*uSe.z);}
k=mix(k,l*vec3(1.75,1.42,1.18),.92*uSe.x);if(uSe.w>0.){k*=mix(vec3(1.),vec3(1.22,1.32,.86),uSe.w);if(fract(h*13.7)>.90)k=mix(k,l*vec3(6.2,5.0,5.3),.62*uSe.w);}}
else if(h>1.95){k*=mix(vec3(1.),vec3(.86,.92,.98),uSe.x);}
float s=snowA(y);if(s>0.&&!(h>.9995&&h<1.95))k=mix(k,vec3(.70,.745,.82),s*smoothstep(.50,1.25,N.y+(ao-.6)*.7+(l-.045)*13.)*(br>0.?.32:.58));return k;}
vec3 hueT(vec3 al,float h){float l=dot(al,vec3(.35,.5,.15));if(h>2.98)return mix(al,vec3(l),.35)*mix(vec3(.62,.86,.55),vec3(1.02,.96,.55),smoothstep(.15,.95,h-3.));if(h>1.95)return al*mix(vec3(.32,.46,.46),vec3(.52,.62,.56),h-2.);if(h>.999)return l*mix(vec3(3.6,2.45,.70),vec3(4.3,3.1,1.05),h-1.);if(h<0.)return al*mix(vec3(1.00,.98,1.10),vec3(1.50,1.24,1.30),h);return al*mix(vec3(.36,.62,.60),vec3(.60,.74,.62),h);}
`;
P.tree=prog(TV+TI+`uniform float uWs,uNr;out vec3 w,n;out vec3 uv;out float hu,fa;void main(){{float nr=uNr*(j.w>1.5?.55:1.);fa=uNr>0.?smoothstep(nr,nr*.85,distance(i.xyz,uCam)):1.;}float s=sin(j.x),c=cos(j.x);mat2 R=mat2(c,s,-s,c);vec3 p=a*i.w;p.y*=j.z;p.xz=R*p.xz;float f=max(a.y,0.)*.10;float g=sin(uT*1.3+i.x*.05+i.z*.04)*.5+.5;p.xz+=vec2(.10,-1.)*(f*f*.10+.02*f*sin(uT*3.1+i.x+a.x*2.))*uWs*.12*(.4+g)*i.w;p+=b*sin(uT*6.+a.x*9.+a.z*7.+a.y*5.)*.012*uWs*.15*step(t.z,1.);w=p+i.xyz;n=b;n.xz=R*n.xz;uv=t;hu=j.y;gl_Position=PJ(w);}`,
TL+`in vec3 w,n;in vec3 uv;in float hu,fa;out vec4 o;uniform sampler2D uA;void main(){if(fa<.01)discard;float bark=step(1.5,uv.z);vec4 t=texture(uA,uv.xy);vec2 sz=vec2(2048.);float lod=max(0.,.5*log2(max(dot(dFdx(uv.xy*sz),dFdx(uv.xy*sz)),dot(dFdy(uv.xy*sz),dFdy(uv.xy*sz)))));float al=bark>.5?1.:clamp((t.a*(1.+lod*.22)-.45-.20*uSe.x*step(-.5,hu)*step(hu,.9995))/max(fwidth(t.a),1e-3)+.5,0.,1.);vec3 V=normalize(uCam-w),N=normalize(n);if(bark<.5)al*=smoothstep(.05,.26,abs(dot(normalize(cross(dFdx(w),dFdy(w))+1e-9),V)));if(al<.02)discard;
vec3 k=bark>.5?vec3(.15,.115,.085)*(.6+.5*fract(sin(floor(w.y*9.)*12.9+floor(uv.x*9.))*437.)):hueT(t.rgb,hu);float ao=bark>.5?.55:min(uv.z,1.);if(bark<.5){float l_=dot(t.rgb,vec3(.4,.5,.1));vec2 dl=clamp(vec2(dFdx(l_),dFdy(l_))*9.,-.9,.9);N=normalize(N-mat3(uIV)*vec3(dl,0.));ao*=.62+.38*smoothstep(.03,.16,l_)+.10;k=seas(k,hu,N,w.y,ao);}o=vec4(enc(fog(leafLit(k,N,ao,V,1.-bark,1.),w)).rgb,al*fa);}`);
P.imp=prog(TV+`uniform mat4 uO;out vec3 n,pp;out vec3 uv;void main(){n=b;pp=a;uv=t;gl_Position=uO*vec4(a,1.);}`,`uniform mat4 uO;in vec3 n,pp;in vec3 uv;layout(location=0)out vec4 o;layout(location=1)out vec4 o2;uniform sampler2D uA;void main(){float bark=step(1.5,uv.z);vec4 t=texture(uA,uv.xy,-1.);if(bark<.5&&(t.a<.36||abs(dot(normalize(cross(dFdx(pp),dFdy(pp))+1e-9),normalize(vec3(uO[0][2],uO[1][2],uO[2][2]))))<.16))discard;vec3 c=bark>.5?vec3(.15,.115,.085):t.rgb;o=vec4(sqrt(c),1.);o2=vec4(normalize(n)*.5+.5,bark>.5?.55:min(uv.z,1.));}`);
P.bill=prog(TI+`uniform vec4 uSz[3];uniform float uNr;out vec3 w,D;out vec2 q0,q1;out float hu,fz,rot,shv,fe,fa;uniform float uFar;uniform sampler2D uB2,uB3;uniform vec3 uRg,uRm;vec4 SB(vec2 x,float l){vec2 u=(x+uRg.y+uRg.x*.5)/(uRg.x*uRg.z),e=abs(u-.5);return max(e.x,e.y)<.4985?textureLod(uB2,u,l):textureLod(uB3,(x+uRm.y+uRm.x*.5)/(uRm.x*uRm.z),max(l-2.,0.));}void main(){shv=.30+.70*smoothstep(.15,.85,SB(i.xz-SUN.xz/SUN.y*-3.5*i.w,1.5).z);vec2 q=vec2(gl_VertexID&1,gl_VertexID>>1);int sp=int(j.w);float rk=fract(j.w),dd=distance(i.xyz,uCam),nr=uNr*(sp==2?.55:1.),gr=1.;fa=nr>0.?smoothstep(nr*.70,nr*.84,dd):1.;
if(uFar>0.){float K=dd<uFar?1.:clamp(1.25-.25*dd/uFar-(dd-uFar)/7000.,.22,1.);gr=K<1.?smoothstep(K,K-.09,rk):1.;gr*=smoothstep(3380.,2650.,dd);}if(fa<=0.||gr<.03){gl_Position=vec4(0,0,2,1);return;}vec4 S=uSz[sp];S.x*=gr;S.y*=gr;vec3 ct=i.xyz+vec3(0.,S.y*i.w*j.z,0.);vec3 d=normalize(ct-uCam);D=d;vec3 r=normalize(vec3(-d.z,0.,d.x)),u=cross(r,d);u.y*=j.z;w=ct+(r*(q.x*2.-1.)+u*(q.y*2.-1.))*S.x*i.w;w-=d*S.x*i.w*.35;
float az=atan(d.x,-d.z)-j.x;float f=az/6.2831853*8.;f=f-8.*floor(f/8.);float a=floor(f);fz=smoothstep(.2,.8,f-a);float el=asin(clamp(-d.y,0.,1.)),e0=el<.55?0.:1.;fe=el<.55?smoothstep(.14,.51,el):smoothstep(.60,1.10,el);float row=float(sp)*3.+e0;vec2 g=clamp(q,.004,.996);g.y=1.-g.y;q0=vec2((a+g.x)/8.,(row+g.y)/9.);q1=vec2((mod(a+1.,8.)+g.x)/8.,(row+g.y)/9.);hu=j.y;rot=j.x;gl_Position=PJ(w);}`,
TL+`in vec3 w,D;in vec2 q0,q1;in float hu,fz,rot,shv,fe,fa;out vec4 o;uniform sampler2D uIA,uIN;void main(){const vec2 dy=vec2(0.,1./9.);vec4 a=mix(texture(uIA,q0),texture(uIA,q1),fz);vec4 a2=mix(texture(uIA,q0+dy),texture(uIA,q1+dy),fz);a=mix(a,a2,fe);vec2 dd=fwidth(q0*vec2(2048.,2304.));float lod=max(0.,log2(max(dd.x,dd.y)));float al=clamp((a.a*(1.+lod*.28)-.42-.16*uSe.x*step(-.5,hu)*step(hu,.9995))/max(fwidth(a.a),.02)+.5,0.,1.);if(al<.02)discard;vec4 m=mix(mix(texture(uIN,q0),texture(uIN,q1),fz),mix(texture(uIN,q0+dy),texture(uIN,q1+dy),fz),fe);vec3 k=a.rgb/max(a.a,.05);k*=k;vec3 N=m.xyz/max(a.a,.05)*2.-1.;float s=sin(rot),c=cos(rot);N.xz=mat2(c,s,-s,c)*N.xz;N=normalize(N+vec3(0,.05,0));o=vec4(enc(fog(leafLit(seas(hueT(k,hu),hu,N,w.y,clamp(m.a/max(a.a,.05),0.,1.)),N,clamp(m.a/max(a.a,.05),0.,1.)*(.55+.45*shv),-D,shv,shv),w)).rgb,al*fa);}`);
/* nubi vicine */
P.cu=prog(`layout(location=0)in vec4 ii;layout(location=1)in vec4 j;out vec2 q0,q1;out vec3 w;layout(location=2)in vec2 gq;out float fz,al;uniform vec3 uDr,uRg;uniform float uLv;uniform sampler2D uD;void main(){vec2 q=gq;vec4 i=ii;i.xyz+=uDr*j.z;vec3 d=normalize(i.xyz-uCam);float bt=smoothstep(.42,.72,d.y);vec2 g=clamp(q,.004,.996);if(j.y<.5){vec2 h=normalize(d.xz);vec3 r=vec3(-h.y,0.,h.x),u=normalize(cross(r,d));w=i.xyz+(r*(q.x*2.-1.)+u*(q.y*2.-1.))*i.w;fz=0.;q0=q1=vec2((j.x+g.x)/4.,(1.-g.y)/2.);al=1.-bt;}
else{vec3 r=normalize(vec3(1.,0.,0.)-d*d.x),u=normalize(cross(r,d));if(u.z>0.)u=-u;w=i.xyz+(r*(q.x*2.-1.)+u*(q.y*2.-1.))*i.w;fz=0.;q0=q1=vec2((j.x+g.x)/4.,(2.-g.y)/2.);al=bt;}al*=smoothstep(.12,.75,length(i.xyz-uCam)/i.w);if(j.z>.5){{vec2 e=abs(i.xz-uCam.xz*uLv);al*=j.w*mix(smoothstep(uRg.y+340.,uRg.y-60.,max(e.x,e.y)),smoothstep(2900.,2450.,max(e.x,e.y)),uLv);}vec2 u=(i.xz+uRg.y+uRg.x*.5)/(uRg.x*uRg.z);if(max(abs(u.x-.5),abs(u.y-.5))<.499)al*=smoothstep(.15,.75,(i.y-textureLod(uD,u,0.).r)/i.w);}gl_Position=al<.012?vec4(0.,0.,2.,1.):PJ(w);}`,`in vec2 q0,q1;in vec3 w;in float fz,al;out vec4 o;uniform sampler2D uCu,uNz;void main(){if(al<.01)discard;vec4 a=texture(uCu,q0),b=texture(uCu,q1);float A=mix(a.a,b.a,fz);if(A<.004)discard;vec3 c=mix(a.rgb*a.a,b.rgb*b.a,fz)/A;c*=c*2.4;c*=mix(L_CD,L_CL,clamp(c.g*.9-.1,0.,1.));vec3 v=normalize(w-uCam);c*=1.+.9*pow(max(dot(v,L_SD),0.),14.)*(1.-A*.6);vec3 f=fog(c,w);o=vec4(enc(f).rgb,A*al);}`);
/* sbuffi: si vedono solo dentro o accanto a una nube */
P.cnp=prog(`layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec4 e;uniform mat4 uM;uniform vec4 uBr;out vec3 w,n,lp;out vec4 q;void main(){vec3 p=a;float c=e.y,u=e.x;if(e.z<3.5){float k=smoothstep(.55,1.,c),b_=mix(uBr.x,uBr.y,smoothstep(.42,.58,u));p.y-=k*k*b_*.55;p.z-=k*b_*.18;float r=sin(u*61.+c*13.-uT*21.)*sin(c*19.-uT*17.+u*9.)*smoothstep(.35,1.,c)+.5*sin(u*113.-uT*37.)*smoothstep(.82,1.,c);p+=b*(r*.0075*uBr.z+.004*sin(uT*3.1+u*9.));}else if(e.z>5.5){p.x+=(.018*sin(uT*9.+c*4.-u*7.)+.010*sin(uT*23.+u*17.))*c*(.4+uBr.z);}w=(uM*vec4(p,1.)).xyz;n=mat3(uM)*b;lp=p;q=e;gl_Position=PJ(w);}`,CSKY+
`in vec3 w,n,lp;in vec4 q;out vec4 o;uniform sampler2DArray uFN;uniform vec3 uCa;
float ROW(float c){float m=9.;m=min(m,abs(c-.04));m=min(m,abs(c-.30));m=min(m,abs(c-.57));m=min(m,abs(c-.83));return m;}
void main(){vec3 V=normalize(uCam-w),N=normalize(n);bool bk=dot(N,V)<0.;if(bk)N=-N;float sd=q.z,u=q.x,c=q.y,ce=u*9.,fc=fract(ce),fw=fwidth(ce),rib=min(fc,1.-fc),mid=abs(fc-.5),dst=length(uCam-w),fd=1.-smoothstep(3.,18.,dst);vec3 al=uCa;float ao=q.w,seam=0.,open=1.;bool pan=sd<3.5,stab=sd>5.5;
vec3 T1=normalize(dFdx(w)*dFdx(u)+dFdy(w)*dFdy(u)+1e-7),T2=normalize(dFdx(w)*dFdx(c)+dFdy(w)*dFdy(c)+1e-7);
if(pan){float cv=fract(sin(floor(ce)*12.9898+7.)*43758.5);al*=.95+.09*cv;
/* cuciture: doppia sulle centine portanti, semplice su quella intermedia, orlo davanti e dietro */
seam=smoothstep(.022+fw,fw*.3,rib)*.85;seam=max(seam,smoothstep(.010+fw,fw*.3,mid)*.45);seam=max(seam,smoothstep(.012,.007,c)*.9);seam=max(seam,smoothstep(.988,.992,c)*.7);
/* grinze: raggi che partono dai punti di attacco e pieghe lungo le centine */
float r=ROW(c),wr=0.;if(sd>1.5){float an=atan(r*9.,rib*3.+.02);wr=sin(an*17.+floor(ce)*3.)*exp(-(r*r*90.+rib*rib*26.))*.42;}
wr+=sin(c*118.+sin(fc*6.28)*3.+cv*20.)*smoothstep(.24,.0,rib)*.17+sin(c*64.+fc*9.)*smoothstep(.16,.0,mid)*.07;wr+=(texture(uFN,vec3(u*7.,c*2.1,0.)).b-.5)*.30;N=normalize(N+T2*wr*(1.-smoothstep(.5,1.6,fw*4.))+T1*(texture(uFN,vec3(u*5.+.3,c*1.7,0.)).b-.5)*.22);}
else if(stab){seam=smoothstep(.02,.0,c)+smoothstep(.97,1.,c)*.8;N=normalize(N+T1*sin(u*40.+c*6.)*.10);}
else{/* centina con foro di sfogo */float d=length(vec2((u-.52)*1.5,q.y-.5));if(sd>4.5&&d<.23)discard;seam=smoothstep(.27,.24,d)*step(4.5,sd);al*=.97;}
/* ripstop: quadretti fini che si vedono solo da vicino */{vec2 g=pan?vec2(u*1100.,c*350.):lp.zy*128.;vec2 gw=fwidth(g);vec2 l=smoothstep(.10,.02,abs(fract(g)-.5))*(1.-smoothstep(.15,.5,gw));al*=1.-.10*max(l.x,l.y);}
al*=mix(1.,.88+.24*texture(uFN,vec3(u*46.,c*22.,0.)).b,fd);
float NL=dot(N,SUN),NV=max(dot(N,V),.02);vec3 R=reflect(-V,N),H=normalize(V+SUN),am=amb(N);vec3 tc=pow(max(al,.01),vec3(1.18));
/* nylon sottile: la luce passa attraverso i due strati, le centine restano in ombra */
float ribS=pan?1.-.42*smoothstep(.10,.0,rib)-.20*smoothstep(.055,.02,mid):.8,tr=(sd>1.5&&sd<2.5?.66:stab?.95:.55)*ribS;float up_=max(SUN.y,0.);
vec3 k=al*(am*.92*mix(.35,1.,ao)+SC*max(NL,0.)*.86*(sd>2.5&&sd<5.5?ao*.6:1.))+tc*SC*max(-NL,0.)*tr*1.25+tc*amb(-N)*.38*ribS;
if(sd>1.5)k+=tc*SC*up_*.30*ribS*mix(.4,1.,ao);/* luce che rimbalza dentro il cassone */
if(sd>1.5&&sd<2.5)k*=(1.-.34*smoothstep(.17,.0,rib)-.10*smoothstep(.07,.0,mid))*(1.-.15*exp(-pow(ROW(c)/.03,2.)))*1.06;if(sd>2.5&&sd<3.5)k*=mix(.30,1.,ao);
k+=SC*max(NL,0.)*min(D_(max(dot(N,H),0.),.20),14.)*.040;k+=env(R,.46)*(.030+.30*pow(1.-NV,5.));k*=1.-.36*clamp(seam,0.,1.);o=enc(dst>60.?fog(k,w):k);}`);
P.dk=prog(`layout(location=0)in vec2 a;uniform vec3 uDo;out vec3 w;void main(){w=vec3(uCam.x+a.x,uDo.x,uCam.z+a.y);gl_Position=PJ(w);}`,CSKY+`in vec3 w;out vec4 o;uniform sampler2D uNz;uniform vec4 uDk;uniform vec3 uDo;
float dn(vec2 x,float h){vec2 u=(x-uDo.yz)*.000115;vec3 a=texture(uNz,u).rgb,b=texture(uNz,u*4.3+.31).rgb,c=texture(uNz,u*17.+.7).rgb;float n=a.r*.62+b.g*.27+c.b*.13+(a.g-.5)*.22;return smoothstep(.0,.24,n-.330-(h<.3?(.3-h)*.42:(h-.3)*(h-.3)*.62));}
void main(){vec3 v=normalize(w-uCam);float up=uDk.z>.5?-1.:1.,vy=max(abs(v.y),.022);float D=length(w-uCam),jt=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);vec3 st=v*(uDk.y/vy/11.);st*=min(1.,900./length(st*11.)*1.);vec3 p=w+st*jt;float T=1.;vec3 c=vec3(0.);vec3 L=SCN,A=amb(vec3(0.,1.,0.));
for(int i=0;i<11;i++){float h=(p.y-uDk.x)/uDk.y;if(h>-.02&&h<1.02){float d=dn(p.xz,h);if(d>.01){float s=dn(p.xz+SUN.xz*150.,min(h+.30,1.)),l=exp(-s*1.7)*(.42+.58*h),a=1.-exp(-d*1.15);vec3 q=vec3(.90,.92,.95)*(L*(.20+.62*l)+A*(.34+.62*h));q+=L*pow(max(dot(v,SUN),0.),10.)*.9*(1.-d);c+=T*a*q;T*=1.-a;if(T<.03)break;}}p+=st;}
float al=(1.-T)*uDk.w*smoothstep(25000.,9000.,D);if(al<.004)discard;c/=max(1.-T,.001);c=mix(c,skyB(normalize(vec3(v.x,.03,v.z))),1.-exp(-D*D*4.2e-9-D*2.2e-5));o=vec4(enc(c).rgb,al);}`);
P.bm=prog(`uniform vec4 uA,uB;out vec2 q;out float fd;void main(){int i=gl_VertexID;float t=float(i>>1)/16.,s=float(i&1)*2.-1.;vec3 c=uA.xyz+uB.xyz*t;vec3 d=normalize(c-uCam),x=normalize(cross(d,uB.xyz));float W=uA.w*(1.+.5*t);vec3 w=c+x*s*W;q=vec2(s,t);float l=length(c-uCam);fd=smoothstep(120.,620.,l)*smoothstep(4600.,2600.,l);gl_Position=PJ(w);}`,CSKY+`in vec2 q;in float fd;out vec4 o;uniform sampler2D uNz;uniform vec4 uA,uB;uniform float uI;void main(){float n=texture(uNz,vec2(q.x*.21+uB.w*7.,uB.w*3.+q.y*.02+uT*.0015)).r,e=1.-q.x*q.x;float a=e*e*(.35+1.3*smoothstep(.35,.75,n))*smoothstep(0.,.10,q.y)*(1.-smoothstep(.45,1.,q.y))*fd*uI*(.75+.25*sin(uT*.13+uB.w*40.));if(a<.003)discard;o=vec4(enc(SCN*vec3(1.,.95,.86)*.62+skyB(vec3(0.,.12,1.))*.5).rgb,min(a,.4));}`);
P.puff=prog(`layout(location=0)in vec4 i;layout(location=1)in vec4 j;out vec2 q;out vec3 w;out float al,sd;void main(){q=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;vec3 d=normalize(i.xyz-uCam),r=normalize(cross(d,vec3(0,1,0))),u=cross(r,d);float c=cos(j.x),s=sin(j.x);vec2 k=mat2(c,s,-s,c)*q;w=i.xyz+(r*k.x+u*k.y)*i.w;float l=length(i.xyz-uCam);al=j.y*smoothstep(3.,16.,l)*smoothstep(115.,60.,l);sd=j.z;gl_Position=PJ(w);}`,`in vec2 q;in vec3 w;in float al,sd;out vec4 o;uniform sampler2D uNz;void main(){float r=dot(q,q);if(r>1.||al<.004)discard;float n=texture(uNz,q*.23+sd).r*.6+texture(uNz,q*.61+sd*1.7).g*.4;float a=smoothstep(.0,.75,(1.-r)*1.25-n*.85)*al;vec3 v=normalize(w-uCam);float s=max(dot(v,SUN),0.);o=vec4(enc(vec3(.78,.83,.88)*L_CD*(.82+.36*n)+vec3(.55,.47,.34)*L_CL*s*s*s).rgb,a);}`);
/* luci notturne: punti che restano visibili da lontano, con alone */
P.deb=prog(`layout(location=0)in vec4 i;layout(location=1)in vec4 j;layout(location=2)in vec2 h;out vec2 q;out vec4 k;flat out vec2 t;void main(){q=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;vec3 d=normalize(i.xyz-uCam),r=normalize(cross(d,vec3(0,1,0))),u=cross(r,d);float c=cos(h.x),s=sin(h.x);vec2 v=q;if(h.y==1.)v*=vec2(1.,.55*(.35+.65*abs(sin(h.x*1.7))));v=mat2(c,s,-s,c)*v;k=j;t=h;gl_Position=PJ(i.xyz+(r*v.x+u*v.y)*i.w);}`,`in vec2 q;in vec4 k;flat in vec2 t;out vec4 o;uniform sampler2D uNz;void main(){float r=dot(q,q);if(r>1.)discard;float a=k.a;if(t.y<.5){float n=texture(uNz,q*.25+t.x).r*.6+texture(uNz,q*.6+t.x*1.7).g*.4;a*=smoothstep(0.,.8,(1.-r)*1.3-n*.8);}else a*=smoothstep(1.,.75,r);vec3 c=k.rgb*(amb(vec3(0,1,0))+SC*.32);o=vec4(enc(c).rgb,a);}`.replace('in vec2 q',CSKY+'in vec2 q'));
P.glow=prog(`layout(location=0)in vec4 i;layout(location=1)in vec4 j;out vec2 q;out vec3 k;void main(){q=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;vec4 p=PJ(i.xyz);float px=2./uRes.y;float r=max(i.w/p.w*1.2,px*1.6);float a=min(1.,i.w/p.w*1.2/(px*1.6));k=j.rgb*L_MX.y*(.08+.92*a)*(a<.45&&gl_InstanceID%3>1?0.:1.)*exp(-p.w/5200.)*(j.w>0.?step(.5,fract(uT*.55+j.w)):1.);gl_Position=p.w<.5?vec4(0.,0.,2.,1.):vec4(p.xy+q*r*vec2(uRes.y/uRes.x,1.)*p.w,p.z-.0002*p.w,p.w);}`,`in vec2 q;in vec3 k;out vec4 o;void main(){float r=dot(q,q);if(r>1.)discard;float a=pow(1.-r,3.)*.45+smoothstep(.10,.0,r);vec3 c=k*a;o=vec4(sqrt(c/(1.+max(c.r,max(c.g,c.b)))),0.);}`);
P.gln=prog(`layout(location=0)in vec4 i;layout(location=1)in vec2 j;uniform vec2 uRf;out float rf;out vec2 q;out vec3 k;void main(){q=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;rf=uRf.x;k=vec3(0.);gl_Position=vec4(0.,0.,2.,1.);vec3 d=uCam-i.xyz;float D=length(d);if(D>9000.||D<25.)return;vec3 V=d/D;float a=fract(i.w*7.13),b=fract(i.w*31.7),c=fract(i.w*113.3);if(dot(V.xz,j)<.16)return;vec3 n=normalize(vec3(j.x,(b-.22)*.42,j.y)+vec3(-j.y,0.,j.x)*(a-.5)*.26),r=reflect(-V,n);float z=dot(normalize(r.xz),normalize(SUN.xz)),e=r.y-SUN.y;
float s=smoothstep(.915,.998,z)*exp(-e*e*4.5)*(1.-smoothstep(.22,.32,SUN.y));s*=.25+1.6*pow(.5+.5*sin(i.w*400.+dot(V,vec3(210.,160.,190.))),5.);s*=(.20+2.3*c*c)*exp(-D/6500.)*mix(1.,.45,smoothstep(400.,2500.,D));if(s<.035)return;
vec3 P_=i.xyz+vec3(j.x,0.,j.y)*.5;float hc=1.,d0=1.;if(uRf.x>.5){/* scia sull'acqua: punto di specchio tra occhio e finestra */hc=uCam.y-uRf.y;float hp=P_.y-uRf.y;if(hc<1.||hp<1.)return;P_=vec3(mix(uCam.xz,P_.xz,hc/(hc+hp)),0.).xzy;P_.y=uRf.y+.6;hc-=.6;d0=length(P_.xz-uCam.xz);s*=.62*pow(1.-clamp((hc+hp)/D,0.,1.),4.);if(s<.02)return;}vec4 p=PJ(P_);if(p.w<.5)return;float px=2./uRes.y,R=max(1.1/p.w*1.2,px*uRes.y/1080.*(4.+15.*min(s,1.4)));k=SC*vec3(1.2,.58,.19)*s*1.7;if(uRf.x>.5){vec2 h=(P_.xz-uCam.xz)/d0;float dq=hc/max(hc/d0-q.y*R*3.2,hc/9000.);P_.xz=uCam.xz+h*dq+vec2(-h.y,h.x)*q.x*R*.55*dq;gl_Position=PJ(P_);}else gl_Position=vec4(p.xy+q*R*vec2(uRes.y/uRes.x,1.)*p.w,p.z-.00003*p.w,p.w);}`,`in vec2 q;in vec3 k;in float rf;out vec4 o;void main(){float r=dot(q,q);if(r>1.)discard;float a;if(rf>.5){float y=gl_FragCoord.y,b=.5+.5*sin(y*.9+k.r*60.+uT*5.)*sin(y*.37-uT*3.1+k.g*90.);a=exp(-pow((q.x+.22*sin(y*.7+uT*4.))*3.2,2.))*pow(1.-abs(q.y),1.6)*b*.8;}else a=exp(-r*26.)*1.5+pow(1.-r,3.)*.10+exp(-abs(q.y)*34.)*pow(1.-abs(q.x),2.)*.22+exp(-abs(q.x)*34.)*pow(1.-abs(q.y),2.)*.12;vec3 c=k*a;o=vec4(sqrt(c/(1.+max(c.r,max(c.g,c.b)))),0.);}`);
P.shc=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uX;uniform float uSw;void main(){vec4 t=textureLod(uX,q,0.);o=vec4(uSw>.5?t.z:t.r);}`);
/* preparazione e post */
P.lay=prog(FSQ,`in vec2 q;layout(location=0)out vec4 o;layout(location=1)out vec4 o2;uniform sampler2D uA,uH;uniform float uSt;void main(){vec2 p=vec2(q.x,q.y),e=1./vec2(textureSize(uH,0));
#define h(x,y) texture(uH,p+e*vec2(x,y)).r
float gx=(h(1,-1)+2.*h(1,0)+h(1,1)-h(-1,-1)-2.*h(-1,0)-h(-1,1)),gy=(h(-1,1)+2.*h(0,1)+h(1,1)-h(-1,-1)-2.*h(0,-1)-h(1,-1));vec2 n=-vec2(gx,gy)*uSt;n/=sqrt(1.+dot(n,n));float H=h(0,0);o=vec4(texture(uA,p).rgb,H);o2=vec4(n*.5+.5,H,1.);}`);
P.nrm=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uH,uA,uB;uniform vec3 uRg;void main(){ivec2 t=ivec2(q*uRg.z);ivec2 m=ivec2(uRg.z-1.);float l=texelFetch(uH,max(t-ivec2(1,0),ivec2(0)),0).r,r=texelFetch(uH,min(t+ivec2(1,0),m),0).r,u=texelFetch(uH,max(t-ivec2(0,1),ivec2(0)),0).r,d=texelFetch(uH,min(t+ivec2(0,1),m),0).r;vec3 n=normalize(vec3((l-r)/(2.*uRg.x),1.,(u-d)/(2.*uRg.x)));o=vec4(n.xz*.5+.5,texture(uA,q).r,texture(uB,vec2(clamp(q.x,.001,.999)/4.,q.y)).r);}`);
P.map=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uB;void main(){float x=clamp(q.x,.001,.999);o=vec4(texture(uB,vec2((x+2.)/4.,q.y)).r,texture(uB,vec2((x+1.)/4.,q.y)).r,texture(uB,vec2((x+3.)/4.,q.y)).r,1.);}`);
P.dn=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uX;uniform float uF;uniform vec2 uE;void main(){vec3 s=vec3(0.);
if(uF>.5){float sw=0.;for(int i=0;i<4;i++){vec3 c=dec(texture(uX,q+uE*(vec2(i&1,i>>1)*2.-1.)).rgb);float l=max(c.r,max(c.g,c.b));c*=smoothstep(1.45,4.6,l);float wk=1./(1.+l*.30);s+=min(c,vec3(24.))*wk;sw+=wk;}s/=sw;}
else{s=texture(uX,q).rgb*.25;for(int i=0;i<4;i++){vec2 d=vec2(i&1,i>>1)*2.-1.;s+=texture(uX,q+uE*d*1.5).rgb*.1875;}}o=vec4(s,1.);}`);
P.up=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uX;uniform vec2 uE;void main(){vec3 s=texture(uX,q).rgb*4.;for(int i=0;i<4;i++){vec2 d=vec2(i&1,i>>1)*2.-1.;s+=texture(uX,q+uE*d).rgb;s+=texture(uX,q+uE*vec2(i==0?1:i==1?-1:0,i==2?1:i==3?-1:0)).rgb*2.;}o=vec4(s/16.,1.);}`);
const FGL=`/* fotogramma generato: per ogni pixel risale a dove si trovava nel fotogramma vero, con la profondita' */
uniform highp sampler2D uDp;uniform vec4 uFo,uNF4;uniform vec2 uTo;uniform mat4 uM0,uLm;uniform float uFv,uRd2,uLo;
vec3 dO(vec2 u){vec2 a=u*2.-1.;if(uFo.x<=0.)return vec3(a*uTo,-1.);a.x*=uFo.z;float l=max(length(a),1e-6),t=atan(l/uFo.y)/uFo.x;return vec3(a/l*sin(t),-cos(t));}
vec2 pN(vec3 v){if(uFe.x<=0.)return v.xy/max(-v.z,1e-4)/uTan*.5+.5;float l=max(length(v.xy),1e-6),t=atan(l,-v.z);vec2 n=v.xy/l*tan(min(t*uFe.x,1.5))*uFe.y;n.x/=uFe.z;return n*.5+.5;}
/* x: distanza, y: 1 se appartiene a pilota e vela */
vec2 rd(vec2 u){vec2 e_=1.1/vec2(textureSize(uDp,0));float d=textureLod(uDp,u,0.).r,dn=min(min(textureLod(uDp,u+vec2(e_.x,0.),0.).r,textureLod(uDp,u-vec2(e_.x,0.),0.).r),min(textureLod(uDp,u+vec2(0.,e_.y),0.).r,textureLod(uDp,u-vec2(0.,e_.y),0.).r));if(uFv>.5&&d>=.0199&&dn>=.0199)d=min(d,dn);bool k=uFv>.5&&d<.0199;vec2 nf=k?uNF4.xy:uNF4.zw;float z=(k?d/.02:uFv>.5?(d-.02)/.98:d)*2.-1.;float r=2.*nf.x*nf.y/(nf.y+nf.x-z*(nf.y-nf.x));if(uFv<.5&&r<140.){vec3 l=(uLm*vec4(dO(u)*r,1.)).xyz;k=l.y>2.2?abs(l.x)<7.&&abs(l.z)<3.2&&l.y<9.5:abs(l.x)<1.1&&abs(l.z)<2.6&&l.y>uLo;}return vec2(r,k?1.:0.);}
vec2 fl(vec2 u,vec2 r){return pN((uM0*vec4(dO(u)*r.x,1.)).xyz);}
`;/* fasci di luce: dal sole verso l'occhio, tagliati da nubi, creste e vela */
P.ray=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uX;uniform vec4 uSs;void main(){vec2 d=(uSs.xy-q)/30.,p=q;vec3 s=vec3(0.);float k=1.;for(int i=0;i<30;i++){p+=d;vec2 u=clamp(p,0.,1.);float in_=step(abs(p.x-u.x)+abs(p.y-u.y),.0001);vec2 e=(p-uSs.xy)*vec2(uSs.z,1.);float r=dot(e,e);s+=min(textureLod(uX,u,0.).rgb,vec3(14.))*(exp(-r*11.)+.05*exp(-r*2.))*k*in_;k*=.968;}
float R_=length((q-uSs.xy)*vec2(uSs.z,1.));o=vec4(s/30.*smoothstep(0.,.16,R_)*exp(-R_*.9)*uSs.w,1.);}`);
const POST=`in vec2 q;out vec4 o;uniform sampler2D uX,uBl,uGr;uniform float uRy,uFm;uniform vec2 uE;uniform vec3 uMb;uniform float uUp,uAs,uK,uSp,uG,uOv;
vec3 agx(vec3 v){const mat3 m=mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,.0792237451477643,.0791661274605434,.879142973793104);v=m*v;v=clamp(log2(max(v,1e-6)),-12.47393,4.026069);v=(v+12.47393)/16.5;vec3 x2=v*v,x4=x2*x2;v=15.5*x4*x2-40.14*x4*v+31.96*x4-6.868*x2*v+.4298*x2+.1191*v-.00232;
float l=dot(v,vec3(.2126,.7152,.0722));v=pow(max(v,0.),vec3(1.25));v=l+(v-l)*1.0;float l2=dot(v,vec3(.2126,.7152,.0722));v=l2+1.10*(v-l2);const mat3 mi=mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,-.0990297440797205,-.0989611768448433,1.15107367264116);return mi*v;}

vec3 zF(ivec2 a,ivec2 m){return texelFetch(uX,clamp(a,ivec2(0),m),0).rgb;}
float zL(vec3 c){return c.g+.5*(c.r+c.b);}
void zD(inout vec2 dr,inout float ln,float w,float a,float b,float c,float d,float e){float dc=d-c,cb=c-b,lx=max(abs(dc),abs(cb)),dx=d-b;dr.x+=dx*w;lx=clamp(abs(dx)/max(lx,1e-5),0.,1.);ln+=lx*lx*w;float ec=e-c,ca=c-a,ly=max(abs(ec),abs(ca)),dy=e-a;dr.y+=dy*w;ly=clamp(abs(dy)/max(ly,1e-5),0.,1.);ln+=ly*ly*w;}
void zT(inout vec3 C,inout float W,vec2 o,vec2 dr,vec2 l2,float lb,float cl,vec3 c){vec2 v=vec2(dot(o,dr),dot(o,vec2(-dr.y,dr.x)))*l2;float d2=min(dot(v,v),cl),wB=.4*d2-1.,wA=lb*d2-1.;wB*=wB;wA*=wA;wB=1.5625*wB-.5625;float w=wB*wA;C+=c*w;W+=w;}
vec3 zUp(vec2 u,out vec3 lo,out vec3 hi){ivec2 S=textureSize(uX,0),M=S-1;vec2 pp=u*vec2(S)-.5,fp=floor(pp);pp-=fp;ivec2 i=ivec2(fp);
vec3 b=zF(i+ivec2(0,-1),M),c=zF(i+ivec2(1,-1),M),e=zF(i+ivec2(-1,0),M),f=zF(i,M),g=zF(i+ivec2(1,0),M),h=zF(i+ivec2(2,0),M),I=zF(i+ivec2(-1,1),M),j=zF(i+ivec2(0,1),M),k=zF(i+ivec2(1,1),M),l=zF(i+ivec2(2,1),M),n=zF(i+ivec2(0,2),M),o=zF(i+ivec2(1,2),M);
float bL=zL(b),cL=zL(c),eL=zL(e),fL=zL(f),gL=zL(g),hL=zL(h),iL=zL(I),jL=zL(j),kL=zL(k),lL=zL(l),nL=zL(n),oL=zL(o);vec2 dr=vec2(0.);float ln=0.;
zD(dr,ln,(1.-pp.x)*(1.-pp.y),bL,eL,fL,gL,jL);zD(dr,ln,pp.x*(1.-pp.y),cL,fL,gL,hL,kL);zD(dr,ln,(1.-pp.x)*pp.y,fL,iL,jL,kL,nL);zD(dr,ln,pp.x*pp.y,gL,jL,kL,lL,oL);
float dR=dot(dr,dr);if(dR<3e-5)dr=vec2(1.,0.);else dr*=inversesqrt(dR);ln=ln*.5;ln*=ln;float st=dot(dr,dr)/max(abs(dr.x),abs(dr.y));vec2 l2=vec2(1.+(st-1.)*ln,1.-.5*ln);float lb=.5-.29*ln,cl=1./lb;vec3 C=vec3(0.);float W=0.;
#define ZT(x,y,t) zT(C,W,vec2(x,y)-pp,dr,l2,lb,cl,t);
ZT(0.,-1.,b)ZT(1.,-1.,c)ZT(-1.,1.,I)ZT(0.,1.,j)ZT(0.,0.,f)ZT(-1.,0.,e)ZT(1.,1.,k)ZT(2.,1.,l)ZT(2.,0.,h)ZT(1.,0.,g)ZT(1.,2.,o)ZT(0.,2.,n)
lo=min(min(f,g),min(j,k));hi=max(max(f,g),max(j,k));
/* affilatura alla RCAS: il massimo che non supera i vicini */vec3 r=clamp(C/W,lo,hi),av=(mix(mix(b,c,pp.x),mix(n,o,pp.x),.5)+mix(mix(e,I,pp.y),mix(h,l,pp.y),.5)+mix(mix(f,g,pp.x),mix(j,k,pp.x),pp.y))/3.;vec3 d=r-av;float nz=max(hi.g-lo.g,1e-3);d*=uSp*1.9*min(1.,nz*14.);lo-=(hi-lo)*.10;hi+=(hi-lo)*.10;return clamp(r+d,max(lo,0.),hi);}
void main(){vec2 p=(q-.5)*vec2(uAs,1.);float r2=dot(p,p),rm=.25*(uAs*uAs+1.);float z=(1.+uK*r2)/(1.+uK*rm);vec2 u=.5+(q-.5)*z*uOv;
vec3 c;if(uUp>.5){vec3 lo,hi;c=dec(zUp(u,lo,hi));}else{
vec2 sz=1./uE,xx=u*sz,cc=floor(xx-.5)+.5,ff=xx-cc,w0=ff*(-.5+ff*(1.-.5*ff)),w1=1.+ff*ff*(-2.5+1.5*ff),w2=ff*(.5+ff*(2.-1.5*ff)),w3=ff*ff*(-.5+.5*ff),w12=w1+w2;vec2 p0=(cc-1.)*uE,p3=(cc+2.)*uE,p12=(cc+w2/w12)*uE;
vec3 cA=texture(uX,vec2(p12.x,p0.y)).rgb,cB=texture(uX,vec2(p0.x,p12.y)).rgb,cC=texture(uX,p12).rgb,cD=texture(uX,vec2(p3.x,p12.y)).rgb,cE=texture(uX,vec2(p12.x,p3.y)).rgb;float kA=w12.x*w0.y,kB=w0.x*w12.y,kC=w12.x*w12.y,kD=w3.x*w12.y,kE=w12.x*w3.y;
vec3 mn=min(min(cA,cB),min(cC,min(cD,cE))),mx=max(max(cA,cB),max(cC,max(cD,cE)));c=dec(clamp((cA*kA+cB*kB+cC*kC+cD*kD+cE*kE)/(kA+kB+kC+kD+kE),mn,mx));
if(uSp>0.){vec3 e0=texture(uX,u+vec2(uE.x,0)).rgb,e1=texture(uX,u-vec2(uE.x,0)).rgb,e2=texture(uX,u+vec2(0,uE.y)).rgb,e3=texture(uX,u-vec2(0,uE.y)).rgb;const vec3 LW=vec3(.30,.59,.11);float l0=dot(e0,LW),l1=dot(e1,LW),l2=dot(e2,LW),l3=dot(e3,LW),lc=dot(cC,LW),hi=max(lc,max(max(l0,l1),max(l2,l3))),lo=min(lc,min(min(l0,l1),min(l2,l3))),eg=smoothstep(.10,.34,(hi-lo)/max(hi,.08));
if(eg>0.){vec2 dr=vec2(l3-l2,l0-l1);dr/=max(max(abs(dr.x),abs(dr.y)),1e-4);vec3 av=.5*(texture(uX,u+dr*uE*.62).rgb+texture(uX,u-dr*uE*.62).rgb);c=mix(c,dec(av),eg*.62);}
vec3 n=dec(e0)+dec(e1)+dec(e2)+dec(e3),h=c-n*.25;c=max(c+clamp(h,-c*.5,c*.5)*uSp*(1.-.75*eg),0.);}
}
if(uMb.z>0.){vec2 dv=u-uMb.xy;float r_=length(dv*vec2(uAs,1.)),lk=uMb.z*smoothstep(.10,.80,r_),a0=texture(uX,u).a;if(a0>.4&&lk*r_>.0012){float jt=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));vec4 s=vec4(0.);for(int i=0;i<8;i++){vec4 t=texture(uX,u-dv*lk*((float(i)+jt)/8.-.5));float k=step(.4,t.a);s+=vec4(t.rgb,1.)*k;}if(s.w>.5)c=mix(c,dec(s.rgb/s.w),smoothstep(.0012,.0040,lk*r_)*smoothstep(.4,.9,a0));}}
vec3 bL=texture(uBl,u).rgb;c+=bL*.115+bL*vec3(.075,.022,.006)*uFm;if(uRy>0.)c+=texture(uGr,u).rgb*uRy;c*=1.-.30*smoothstep(.45,1.45,r2/rm*1.1);c*=uG*1.06;c=agx(c);c=mix(c,c*c*(3.-2.*c),.34);
{float gd=max(c.g-max(c.r,c.b),0.),bd=max(c.b-max(c.r,c.g),0.);c+=vec3(.20,-.26,.05)*gd+vec3(.03,.09,-.15)*bd;float l=dot(c,vec3(.2126,.7152,.0722));c=mix(vec3(l),c,.97-.12*smoothstep(.45,.95,l));c=c*vec3(1.008,1.,.985)+vec3(.006,.008,.011)*(1.-l);}
float g=fract(sin(dot(gl_FragCoord.xy+fract(uT)*61.,vec2(12.9898,78.233)))*43758.5453);if(uFm>0.){float L_=dot(c,vec3(.2126,.7152,.0722));vec2 gp=gl_FragCoord.xy*.72+fract(uT*vec2(7.3,3.9))*311.,gi=floor(gp),gf=gp-gi;
#define H_(o) fract(sin(dot(gi+o,vec2(127.1,311.7)))*43758.5453)
float gn=mix(mix(H_(vec2(0.)),H_(vec2(1.,0.)),gf.x),mix(H_(vec2(0.,1.)),H_(vec2(1.)),gf.x),gf.y)-.5;c+=gn*(.052*(1.-L_)*smoothstep(.0,.22,L_)+.014)*uFm;vec3 t_=c*c*(3.-2.*c);c=mix(c,t_,.10*uFm);c=mix(c,c*vec3(1.035,1.004,.955)+vec3(.010,.004,-.004),smoothstep(.30,.95,L_)*uFm);c=mix(c,c*vec3(.955,1.,1.035)+vec3(.006,.010,.018),smoothstep(.40,.0,L_)*uFm);c=min(c,vec3(1.));c=mix(c,vec3(.985)-(vec3(.985)-c)*.965,uFm);}c+=(g-.5)*.012;o=vec4(clamp(c,0.,1.),1.);}`;P.post=prog(FSQ,POST);
/* paesaggio riproiettato dietro al pilota, che invece viene disegnato davvero */
P.warp=prog(FSQ,`in vec2 q;out vec4 o;uniform sampler2D uX;uniform vec2 uE;${FGL}
bool wd(vec2 s){return max(max(rd(s).y,max(rd(s+uE).y,rd(s-uE).y)),max(rd(s+vec2(uE.x,-uE.y)).y,rd(s+vec2(-uE.x,uE.y)).y))<.5;}
void main(){vec2 u=q,r=rd(u);if(r.y>.5){r=vec2(400.,0.);for(int i=0;i<8;i++){float a=float(i)*.785398+.2;vec2 t=rd(clamp(u+vec2(cos(a),sin(a))*uE*uRd2*1.5,vec2(0.),vec2(1.)));if(t.y<.5){r=t;break;}}}
vec2 s=u;for(int i=0;i<3;i++)s+=u-fl(s,r);vec2 t=rd(s);if(t.y<.5&&abs(t.x-r.x)>.02*r.x){vec2 z=s+u-fl(s,t);z+=u-fl(z,t);vec2 t2=rd(z);if(t2.y<.5&&abs(t2.x-t.x)<=abs(t.x-r.x)){s=z;s+=u-fl(s,t2);}}
s=abs(s);s=1.-abs(1.-s);
if(!wd(s)){vec2 z=s;float k=1.6;for(int j=0;j<6;j++){bool ok=false;for(int i=0;i<8;i++){float a=float(i)*.785398+float(j)*.4;vec2 c=clamp(s+vec2(cos(a),sin(a))*uE*k,vec2(0.),vec2(1.));if(wd(c)){z=c;ok=true;break;}}if(ok)break;k*=1.75;}s=z;}
/* Catmull-Rom a 5 letture: stessa nitidezza del fotogramma vero */
vec2 sz=1./uE,x=s*sz,c=floor(x-.5)+.5,f=x-c,w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w12=w1+w2;vec2 p0=(c-1.)*uE,p3=(c+2.)*uE,p12=(c+w2/w12)*uE;
vec4 C=vec4(texture(uX,vec2(p12.x,p0.y)).rgb,1.)*w12.x*w0.y+vec4(texture(uX,vec2(p0.x,p12.y)).rgb,1.)*w0.x*w12.y+vec4(texture(uX,p12).rgb,1.)*w12.x*w12.y+vec4(texture(uX,vec2(p3.x,p12.y)).rgb,1.)*w3.x*w12.y+vec4(texture(uX,vec2(p12.x,p3.y)).rgb,1.)*w12.x*w3.y;o=vec4(clamp(C.rgb/C.a,0.,1.),1.);}`);
}
/* ---------- texture ---------- */
const TX={},VA={};
const params=(t,mip,rep,near)=>{const g=gl;g.texParameteri(t,g.TEXTURE_MAG_FILTER,near?g.NEAREST:g.LINEAR);g.texParameteri(t,g.TEXTURE_MIN_FILTER,near?g.NEAREST:mip?g.LINEAR_MIPMAP_LINEAR:g.LINEAR);const w=rep?g.REPEAT:g.CLAMP_TO_EDGE;g.texParameteri(t,g.TEXTURE_WRAP_S,w);g.texParameteri(t,g.TEXTURE_WRAP_T,w);if(mip){g.generateMipmap(t);if(ANI)g.texParameterf(t,ANI.TEXTURE_MAX_ANISOTROPY_EXT,min(2,g.getParameter(ANI.MAX_TEXTURE_MAX_ANISOTROPY_EXT)))}};
const texImg=(img,o={})=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);gl.texImage2D(gl.TEXTURE_2D,0,o.srgb?gl.SRGB8_ALPHA8:gl.RGBA8,gl.RGBA,gl.UNSIGNED_BYTE,img);params(gl.TEXTURE_2D,o.mip,o.rep,o.near);if(o.repX)gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.REPEAT);return t};
const texRaw=(w,h,f,F,ty,d,o={})=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);gl.texImage2D(gl.TEXTURE_2D,0,f,w,h,0,F,ty,d);params(gl.TEXTURE_2D,o.mip,o.rep,o.near);return t};
/* pixel esatti di un'immagine senza perdita, via GPU */
function pixels(img){const t=texImg(img,{near:1}),f=gl.createFramebuffer(),w=img.width,h=img.height,o=new Uint8Array(w*h*4);gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);gl.pixelStorei(gl.PACK_ALIGNMENT,1);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,o);gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.deleteFramebuffer(f);gl.deleteTexture(t);return o}
const FS=/*FS*/{"c_height.webp":1927386,"c_maps.webp":509604,"c_shadow.webp":535402,"c_world.json":656758,"chioma.webp":525238,"chioma_h.webp":109736,"cielo_c.webp":50596,"cielo_d.webp":98782,"cielo_n.webp":68362,"cielo_s.webp":107236,"cliff2.webp":391062,"cliff2_h.webp":65518,"cliffm.webp":198624,"cliffm_h.webp":99132,"cu.webp":171154,"fab.webp":691782,"foam.webp":61320,"geo.json":3274,"geo.webp":4132350,"grass.webp":383506,"grass2.webp":266414,"grass2_h.webp":208506,"grass_h.webp":187856,"kM_height.webp":3014386,"kM_maps.webp":448534,"kM_shadow.webp":1926,"k_height.webp":1498458,"k_map.webp":1064940,"k_maps.webp":374182,"k_oshade.webp":1926,"k_outer.webp":713164,"k_sat.webp":231418,"k_satm.webp":393010,"k_satw.webp":123950,"k_shadow.webp":7518,"k_via.webp":259872,"k_via0.webp":208830,"k_world.json":162729,"lM_height.webp":2052466,"lM_maps.webp":237408,"lM_shadow.webp":1926,"l_height.webp":1481158,"l_map.webp":703700,"l_maps.webp":376606,"l_oshade.webp":1926,"l_outer.webp":408640,"l_sat.webp":221798,"l_satm.webp":374012,"l_satw.webp":74498,"l_shadow.webp":7518,"l_via.webp":546788,"l_via0.webp":448730,"l_world.json":813349,"leaf.webp":1112948,"mM_height.webp":868418,"mM_maps.webp":730582,"mM_shadow.webp":121536,"m_height.webp":2195298,"m_maps.webp":650258,"m_oshade.webp":127132,"m_outer.webp":851800,"m_shadow.webp":470260,"m_world.json":1351939,"moss.webp":464312,"moss_h.webp":155440,"muri.webp":366304,"muri_n.webp":302234,"pM_height.webp":410574,"pM_maps.webp":415292,"pM_shadow.webp":36934,"p_height.webp":935298,"p_maps.webp":244262,"p_oshade.webp":90148,"p_outer.webp":733688,"p_shadow.webp":220708,"p_world.json":588075,"plough.webp":169056,"plough_h.webp":146544,"rock.webp":353352,"rock_h.webp":73356,"rockm.webp":280026,"rockm_h.webp":79886,"rosa.webp":33404,"sand.webp":30088,"sand_h.webp":146906,"sassi.webp":225514,"sassi_h.webp":220452,"soil.webp":256446,"soil2.webp":132156,"soil2_h.webp":97420,"soil_h.webp":145736,"tM_height.webp":739970,"tM_maps.webp":105786,"tM_shadow.webp":1926,"t_height.webp":970300,"t_map.webp":594270,"t_maps.webp":250032,"t_oshade.webp":1926,"t_outer.webp":182930,"t_sat.webp":124040,"t_satm.webp":128118,"t_satw.webp":85194,"t_shadow.webp":7518,"t_via.webp":573862,"t_via0.webp":489302,"t_world.json":525377,"wave.png":576670,"wheat.webp":316484,"wheat2.webp":394562,"wheat2_h.webp":422336,"wheat_h.webp":373126}/*FS*/;let got=0,TOTAL=1,LTX='Carico la mappa',onP=null;const progress=(p,t)=>{const v=clamp(p*100,3,100)+'%';$('bar').style.setProperty('--p',v);$('lmsg').innerHTML='Caricamento<b>'+round(clamp(p)*100)+'%</b>';onP&&onP(p)};
const mime=n=>n.endsWith('png')?'image/png':n.endsWith('json')?'application/json':'image/webp';
async function fetchB(n){const em=$('a-'+n);if(em){/* versione in un solo file */const s=atob(em.textContent),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);got+=u.length;progress(got/TOTAL*.8,LTX);await new Promise(r=>setTimeout(r));return new Blob([u],{type:mime(n)})}
 const r=await fetch('assets/'+n);if(!r.ok)throw Error('manca '+n);if(!r.body)return r.blob();const rd=r.body.getReader(),c=[];for(;;){const{done,value}=await rd.read();if(done)break;c.push(value);got+=value.length;progress(got/TOTAL*.8,LTX)}return new Blob(c,{type:mime(n)})}
const loadI=async n=>createImageBitmap(await fetchB(n),{premultiplyAlpha:'none',colorSpaceConversion:'none'});
const bt=(u,t,l,k=gl.TEXTURE_2D)=>{gl.activeTexture(gl.TEXTURE0+u);gl.bindTexture(k,t);if(l)gl.uniform1i(l,u)};
let OVC=0,FOG=[5200,.0001,0,200],INC=0,ROAD=[0,0,1,0],TOWNU=[0,0,0];let VP=I4,CAM=[0,0,0],time=0,WSM=I4,WSON=0,WSR=-1,WSK=null,WSC=[1e9,0,0];
const FE={on:[0,0,0,0],v:I4,iv:I4,nf:[1,1e4],tan:[1,1]};
let LV_=1;const LGT=new Float32Array(54);const use=p=>{gl.useProgram(p.p);if(p.uL&&p.lv!=LV_){p.lv=LV_;gl.uniform3fv(p.uL,LGT)}p.uVP&&gl.uniformMatrix4fv(p.uVP,false,VP);p.uFe&&gl.uniform4fv(p.uFe,FE.on);p.uV&&gl.uniformMatrix4fv(p.uV,false,FE.v);p.uIV&&gl.uniformMatrix4fv(p.uIV,false,FE.iv);p.uNF&&gl.uniform2fv(p.uNF,FE.nf);p.uTan&&gl.uniform2fv(p.uTan,FE.tan);p.uRes&&gl.uniform2f(p.uRes,RT.w,RT.h);p.uCam&&gl.uniform3fv(p.uCam,CAM);p.uSe&&gl.uniform4fv(p.uSe,SEV);p.uT&&gl.uniform1f(p.uT,time);p.uSky&&bt(0,TX.sky,p.uSky);p.uWM&&gl.uniformMatrix4fv(p.uWM,false,WSM);if(p.uWs3){bt(8,TX.ws,p.uWs3);gl.uniform1f(p.uWo,WSON?WSR:0)}p.uB2&&bt(9,TX.b,p.uB2);p.uB3&&bt(11,MID?TX.Mb:TX.b,p.uB3);p.uRg&&gl.uniform3fv(p.uRg,RG0);p.uRm&&gl.uniform3fv(p.uRm,RG1);p.uZ2&&gl.uniform2fv(p.uZ2,MI.z2);p.uHo&&gl.uniform2f(p.uHo,HO,CO);p.uFree&&gl.uniform1f(p.uFree,0);p.uFg&&gl.uniform4fv(p.uFg,FOG);p.uIn&&gl.uniform1f(p.uIn,INC);p.uCop&&gl.uniform1f(p.uCop,OVC);p.uRd&&gl.uniform4fv(p.uRd,ROAD);p.uTw&&gl.uniform3fv(p.uTw,TOWNU);p.uSa&&bt(12,TX.sa,p.uSa);p.uSm&&bt(14,TX.sm_,p.uSm);p.uVi&&bt(15,TX.vi,p.uVi);p.uSwd&&bt(13,TX.sw,p.uSwd);p.uRk&&gl.uniform1f(p.uRk,MI.k==2?7:2);if(p.uTW&&TX.mu){bt(6,TX.mu,p.uTW,gl.TEXTURE_2D_ARRAY);bt(7,TX.mn,p.uTV,gl.TEXTURE_2D_ARRAY)}return p};
const vao=(arr,sizes,idx,o={})=>{const v=gl.createVertexArray();gl.bindVertexArray(v);const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,arr,o.dyn?gl.DYNAMIC_DRAW:gl.STATIC_DRAW);const st=sizes.reduce((a,s)=>a+s[1],0)*4;let f=0;for(const[l,s]of sizes){gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,s,gl.FLOAT,false,st,f);if(o.inst)gl.vertexAttribDivisor(l,1);f+=s*4}let n=arr.byteLength/st,ty=0;if(idx){const e=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,e);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);n=idx.length;ty=idx.BYTES_PER_ELEMENT==4?gl.UNSIGNED_INT:gl.UNSIGNED_SHORT}gl.bindVertexArray(null);return{v,b,n,ty,s:1}};
/* programmi del terreno per ogni mappa */
const PC={};function mapShaders(k,lv){const id=k+(lv?'s'+lv:'');if(!PC[id]){const D='#define MP '+k+'\n'+(lv?'#define SAT\n':'')+(lv==3?'#define SKI\n':'')+(lv==2?'#define SEA\n':''),o=PC[id]={};o.ter=prog(TERV,TERF,D);o.bake=prog(BAKV,TERF.replace('in vec3 w;','in vec3 w_;uniform sampler2D uD2;').replace('void main(){','void main(){vec2 bq=gl_FragCoord.xy/uRg.z;vec3 w=vec3(bq*uRg.x*uRg.z-uRg.y-uRg.x*.5,0.).xzy;w.y=texture(uD2,bq).r;'),D+'#define BAKE\n');
 if(k)o.out=prog(`layout(location=0)in vec3 a;out vec3 w;void main(){w=a;gl_Position=PJ(w);}`,`#if MP==2
#define ROCK 7.
#define RKS vec4(1.54,1.54,2.04,1.)
#else
#define ROCK 6.
#define RKS vec4(1.)
#endif
in vec3 w;out vec4 o;uniform vec2 uHo;uniform sampler2D uON,uNz;uniform sampler2DArray uTA,uTN;
#ifdef SAT
uniform sampler2D uSwd;
#endif
void main(){vec4 t=texture(uON,(w.xz+uHo.x+uHo.y*.5)/(2.*uHo.x));vec3 n;n.xz=(t.xy*2.-1.);n.y=sqrt(max(.03,1.-dot(n.xz,n.xz)));vec3 V=uCam-w;float dist=length(V);V/=dist;vec4 m=texture(uNz,w.xz*.0021),f=texture(uNz,w.xz*.0173),g=texture(uNz,w.xz*.00041);float sl=1.-n.y,fd=1.-smoothstep(3000.,9000.,dist);
vec2 sw=abs(n.z)>abs(n.x)?vec2(1.,0.):vec2(0.,1.);vec4 rt=vec4(.33,.30,.275,1.);vec2 rn=vec2(0.);if(dist<9000.&&sl>.05){vec2 ux=vec2(sw.x>.5?w.x:w.z,-w.y)*.0052;rt=mix(rt,texture(uTA,vec3(ux,ROCK))*RKS,fd);rn=(texture(uTN,vec3(ux,ROCK)).rg-.5)*fd;}
vec3 rk=mix(vec3(.33,.30,.275),rt.rgb,.9)*mix(vec3(.72,.68,.64),vec3(1.14,1.10,1.02),smoothstep(.3,.7,g.r*.5+m.r*.5));
#if MP==1
float hh=w.y+(m.r-.5)*300.+(g.g-.5)*160.;float lim=760.;rk=mix(rk,rk*vec3(1.12,.94,.74),smoothstep(.45,.75,m.g)*.7);
#else
float hh=w.y+(m.r-.5)*300.+(g.g-.5)*300.;float lim=620.;rk*=vec3(1.05,1.,.93);
#endif
float wo=smoothstep(.38,.55,g.b*.55+m.b*.45+.10)*smoothstep(lim+120.,lim-140.,hh);float rk2=smoothstep(850.,1400.,hh);float rw=smoothstep(mix(.19,.07,rk2),mix(.30,.18,rk2),sl+(m.b-.5)*.10);
vec3 gr=mix(vec3(.088,.103,.046),vec3(.225,.200,.105),smoothstep(.25,.70,m.g*.6+g.r*.4));gr=mix(gr*vec3(1.,1.12,.92),vec3(.215,.19,.145),smoothstep(980.,1380.,hh));
#if MP==2
{float fl=smoothstep(330.,140.,w.y)*smoothstep(.05,.01,sl);vec2 c=vec2(w.x*.93+w.z*.36,-w.x*.36+w.z*.93)/vec2(290.,170.)+(m.rg-.5)*.6;vec2 ci=floor(c);float h=fract(sin(dot(ci,vec2(12.9898,78.233)))*43758.5453);vec3 fc=h<.30?gr:h<.52?vec3(.46,.32,.12):h<.66?vec3(.215,.145,.09):h<.82?vec3(.07,.112,.03):vec3(.34,.24,.09);gr=mix(gr,fc,fl*(1.-smoothstep(9000.,16000.,dist)*.5));wo*=1.-fl*.75;}
#endif
vec3 al=mix(gr,rk,rw);al=mix(al,vec3(.030,.044,.020)*(.7+.6*f.g),wo*(1.-rw*.7));
float vm=textureLod(uNz,w.xz*.000105+.21,2.).r;float ln=mix(1180.,2350.,smoothstep(.47,.60,vm));
#if MP==2
ln=mix(1050.,1500.,smoothstep(.45,.62,vm));
#endif
float sno=smoothstep(ln,ln+330.,w.y+(m.r-.5)*430.+(f.g-.5)*150.)*smoothstep(.60,.34,sl+(m.b-.5)*.20);sno=max(sno,smoothstep(ln+420.,ln+720.,w.y)*smoothstep(.72,.50,sl+(m.b-.5)*.2));al=mix(al,vec3(.80,.83,.88),sno);
#ifdef SAT
al=texture(uSwd,(w.xz+uHo.x)/(2.*uHo.x)).rgb;sno=0.;rw=0.;wo=smoothstep(.095,.050,dot(al,vec3(.35,.5,.15)));if(fd>0.){vec4 cp=texture(uTA,vec3(w.xz*.0156,3.));al*=mix(1.,dot(cp.rgb,vec3(.35,.5,.15))/.112*(.55+.9*cp.a),wo*fd);}
{float l=dot(al,vec3(.35,.5,.15));al=mix(al,l*vec3(1.42,1.02,.50),.45*uSe.z*(1.-smoothstep(.45,.65,sl)));if(uSe.x>0.){float sn=snowA(w.y+(m.r-.5)*420.+(f.g-.5)*160.)*smoothstep(.78,.50,sl+(m.b-.5)*.24)*mix(1.,.20,wo);
#ifdef SEA
sn*=smoothstep(60.,200.,w.y);
#endif
al=mix(al,vec3(.72,.76,.83),sn);sno=sn;}}
#endif
vec3 N=normalize(n+vec3(rn.x*sw.x,-rn.y,rn.x*sw.y)*2.2*rw*(1.-.7*sno)*fd+vec3(f.r-.5,0.,f.b-.5)*.5*wo*fd);{vec4 q=texture(uNz,w.xz*.0057+.4);float kd=smoothstep(.04,.30,sl)*(1.-wo)*(1.-smoothstep(9000.,19000.,dist));N=normalize(N+vec3((m.r-.5)*.7+(q.r-.5)*.8+(f.r-.5)*.45*fd,0.,(m.g-.5)*.7+(q.b-.5)*.8+(f.b-.5)*.45*fd)*kd);al*=1.-.28*kd*smoothstep(.52,.30,q.g);}float sh=smoothstep(.04,.96,t.z);sh*=1.-.72*smoothstep(.62,.72,texture(uNz,w.xz*.00021+vec2(uT*.00028,.1)).r);float wt=0.;
#if MP==2
{float dr=abs(w.z-(1180.+170.*sin(w.x/520.+1.)+60.*sin(w.x/190.)))/1.03;wt=smoothstep(36.,31.,dr);al=mix(al,vec3(.10,.115,.05),smoothstep(60.,40.,dr)*(1.-wt));al=mix(al,vec3(.020,.045,.042),wt);}
#elif defined(SAT)
wt=smoothstep(1.3,.4,w.y);al=mix(al,vec3(.010,.030,.042),wt);if(wt>0.){float wk=exp(-dist*.0005);N=normalize(N+vec3(f.r-.5,0.,f.b-.5)*.10*wk*wt);}
#else
{float dr=abs(w.z-(950.+420.*sin(w.x/2900.+.4)+130.*sin(w.x/1150.+2.)+90.*sin(w.x/330.)+45.*sin(w.x/140.+1.)));al=mix(al,vec3(.40,.385,.35)*(.85+.3*f.r),smoothstep(168.,140.,dr+(m.g-.5)*50.));}
#endif
if(wt>0.)N=normalize(mix(N,vec3(0.,1.,0.),wt));
vec3 c=al*(amb(N)*mix(.85,.62,wo)+SC*max(dot(N,SUN),0.)*sh)+sno*vec3(.10,.13,.20)*AUN;if(wt>0.){vec3 R=reflect(-V,N);R.y=abs(R.y);c+=wt*skyB(R)*F_(max(dot(N,V),0.),vec3(.03)).x;}o=enc(fog(c,w));}`,D)}
 const o=PC[id];P.ter=o.ter;P.bake=o.bake;P.out=o.out}
/* ---------- bersagli di rendering ---------- */
const RT={w:0,h:0};let OVS=1;/* con i fotogrammi generati si disegna un po' oltre i bordi */let PVF=null;/* pose dell'ultimo fotogramma vero */
function target(w,h){const fg=K.g!='0';if(RT.w==w&&RT.h==h&&RT.q==K.q&&RT.fg==fg)return;const g=gl;RT.fg=fg;RT.dt&&g.deleteTexture(RT.dt);RT.dt=null;if(RT.t2){g.deleteTexture(RT.t2);g.deleteFramebuffer(RT.r2);RT.t2=null}PVF=null;for(const k of['ms','rs'])RT[k]&&g.deleteFramebuffer(RT[k]);for(const k of['c','d'])RT[k]&&g.deleteRenderbuffer(RT[k]);RT.t&&g.deleteTexture(RT.t);(RT.bl||[]).forEach(b=>{g.deleteTexture(b.t);g.deleteFramebuffer(b.f)});RT.w=w;RT.h=h;const F=HDR?g.RGBA16F:g.RGBA8,MF=g.RGB10_A2,S=min({hd:4,ultra:4,alta:4,fluida:4}[K.q]||4,g.getParameter(g.MAX_SAMPLES));RT.q=K.q;
 RT.ms=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,RT.ms);RT.c=g.createRenderbuffer();g.bindRenderbuffer(g.RENDERBUFFER,RT.c);g.renderbufferStorageMultisample(g.RENDERBUFFER,S,MF,w,h);g.framebufferRenderbuffer(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.RENDERBUFFER,RT.c);RT.d=g.createRenderbuffer();g.bindRenderbuffer(g.RENDERBUFFER,RT.d);g.renderbufferStorageMultisample(g.RENDERBUFFER,S,g.DEPTH_COMPONENT24,w,h);g.framebufferRenderbuffer(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.RENDERBUFFER,RT.d);
 const mk=(w,h,m)=>{const t=texRaw(w,h,m?MF:F,g.RGBA,m?g.UNSIGNED_INT_2_10_10_10_REV:HDR?g.HALF_FLOAT:g.UNSIGNED_BYTE,null),f=g.createFramebuffer();g.bindFramebuffer(g.FRAMEBUFFER,f);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0);return{t,f,w,h}};const r=mk(w,h,1);RT.t=r.t;RT.rs=r.f;if(fg){RT.dt=texRaw(w,h,g.DEPTH_COMPONENT24,g.DEPTH_COMPONENT,g.UNSIGNED_INT,null,{near:1});g.bindFramebuffer(g.FRAMEBUFFER,r.f);g.framebufferTexture2D(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.TEXTURE_2D,RT.dt,0);if(g.checkFramebufferStatus(g.FRAMEBUFFER)!=g.FRAMEBUFFER_COMPLETE){g.framebufferTexture2D(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.TEXTURE_2D,null,0);g.deleteTexture(RT.dt);RT.dt=null}else{const e=mk(w,h,1);RT.t2=e.t;RT.r2=e.f;g.bindFramebuffer(g.FRAMEBUFFER,e.f);g.framebufferTexture2D(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.TEXTURE_2D,RT.dt,0)}}RT.bl=[];let a=w>>1,b=h>>1;for(let i=0;i<5;i++){a=max(2,a>>1);b=max(2,b>>1);RT.bl.push(mk(a,b))}}
/* over: disegna i cordini sopra una copia, cosi' l'originale resta pulito per il fotogramma generato */
function post(as,k,over){const g=gl;RT.dt||g.invalidateFramebuffer(g.FRAMEBUFFER,[g.DEPTH_ATTACHMENT]);g.bindFramebuffer(g.READ_FRAMEBUFFER,RT.ms);g.bindFramebuffer(g.DRAW_FRAMEBUFFER,RT.rs);g.blitFramebuffer(0,0,RT.w,RT.h,0,0,RT.w,RT.h,g.COLOR_BUFFER_BIT|(RT.dt?g.DEPTH_BUFFER_BIT:0),g.NEAREST);g.invalidateFramebuffer(g.READ_FRAMEBUFFER,RT.dt?[g.COLOR_ATTACHMENT0,g.DEPTH_ATTACHMENT]:[g.COLOR_ATTACHMENT0]);
 let T_=RT.t;if(over){g.bindFramebuffer(g.READ_FRAMEBUFFER,RT.rs);g.bindFramebuffer(g.DRAW_FRAMEBUFFER,RT.r2);g.blitFramebuffer(0,0,RT.w,RT.h,0,0,RT.w,RT.h,g.COLOR_BUFFER_BIT,g.NEAREST);g.bindFramebuffer(g.FRAMEBUFFER,RT.r2);g.viewport(0,0,RT.w,RT.h);g.enable(g.DEPTH_TEST);over();T_=RT.t2}
 g.disable(g.DEPTH_TEST);g.disable(g.BLEND);g.bindVertexArray(VA.none);let p=use(P.dn),src={t:T_,w:RT.w,h:RT.h};RT.bl.forEach((b,i)=>{g.bindFramebuffer(g.FRAMEBUFFER,b.f);g.viewport(0,0,b.w,b.h);bt(1,src.t,p.uX);g.uniform1f(p.uF,i?0:1);g.uniform2f(p.uE,.5/src.w,.5/src.h);if(!i)g.uniform2f(p.uE,.5/src.w,.5/src.h);g.drawArrays(g.TRIANGLES,0,3);src=b});
 p=use(P.up);g.enable(g.BLEND);g.blendFunc(g.ONE,g.ONE);for(let i=RT.bl.length-1;i>0;i--){const b=RT.bl[i],d=RT.bl[i-1];g.bindFramebuffer(g.FRAMEBUFFER,d.f);g.viewport(0,0,d.w,d.h);bt(1,b.t,p.uX);g.uniform2f(p.uE,1/b.w,1/b.h);g.drawArrays(g.TRIANGLES,0,3)}g.disable(g.BLEND);
 rays(as,T_);final(P.post,as,k,null,T_)}
let RYS=0;const sunNdc=()=>{const s=SUN,e=FE.v,v=[e[0]*s[0]+e[4]*s[1]+e[8]*s[2],e[1]*s[0]+e[5]*s[1]+e[9]*s[2],e[2]*s[0]+e[6]*s[1]+e[10]*s[2]],l=hypot(v[0],v[1])||1e-6,t=Math.atan2(l,-v[2]),o=FE.on;if(o[0]<=0){if(v[2]>-.05)return null;return[v[0]/-v[2]/FE.tan[0]*.5+.5,v[1]/-v[2]/FE.tan[1]*.5+.5]}if(t*o[0]>1.5)return null;const r=Math.tan(t*o[0])*o[1];return[v[0]/l*r/o[2]*.5+.5,v[1]/l*r*.5+.5]};
function rays(as,T_){RYS=0;const q=sunNdc();if(!q||K.q=='fluida'&&LOWR>1)return;const e=max(abs(q[0]-.5),abs(q[1]-.5))-.5,a=clamp(1-e/.45)*(WX().s>.6?1:WX().s*1.1);if(a<=.02)return;const g=gl,w=max(2,RT.w>>2),h=max(2,RT.h>>2);if(!RT.gr||RT.gr.w!=w||RT.gr.h!=h){if(RT.gr){g.deleteTexture(RT.gr.t);g.deleteFramebuffer(RT.gr.f)}const t=texRaw(w,h,HDR?g.RGBA16F:g.RGBA8,g.RGBA,HDR?g.HALF_FLOAT:g.UNSIGNED_BYTE,null),f=g.createFramebuffer();g.bindTexture(g.TEXTURE_2D,t);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_S,g.CLAMP_TO_EDGE);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_WRAP_T,g.CLAMP_TO_EDGE);g.bindFramebuffer(g.FRAMEBUFFER,f);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0);RT.gr={t,f,w,h}}
 g.disable(g.BLEND);g.bindFramebuffer(g.FRAMEBUFFER,RT.gr.f);g.viewport(0,0,w,h);const p=use(P.ray);bt(1,RT.bl[0].t,p.uX);g.uniform4f(p.uSs,q[0],q[1],as,a);g.drawArrays(g.TRIANGLES,0,3);RYS={d:.55,s:.46,a:.42}[K.o]||.5}
function final(P_,as,k,set,T_=RT.t,sp=.40){const g=gl;g.disable(g.DEPTH_TEST);g.disable(g.BLEND);g.bindVertexArray(VA.none);g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,cv.width,cv.height);const p=use(P_);bt(1,T_,p.uX);bt(2,RT.bl[0].t,p.uBl);if(p.uRy){g.uniform1f(p.uRy,RYS);RT.gr&&bt(3,RT.gr.t,p.uGr)}g.uniform2f(p.uE,1/RT.w,1/RT.h);g.uniform1f(p.uAs,as);g.uniform1f(p.uK,k);g.uniform1f(p.uSp,sp);p.uUp&&g.uniform1f(p.uUp,cv.height>RT.h*1.12?1:0);g.uniform1f(p.uOv,OVS);g.uniform1f(p.uG,EXPO);p.uMb&&g.uniform3fv(p.uMb,MBL());p.uFm&&g.uniform1f(p.uFm,K.fm==='0'?0:K.q=='fluida'?.55:K.q=='alta'?.75:1);set&&set(p);g.drawArrays(g.TRIANGLES,0,3)}
let EXPO=.85;
const MBL=()=>{const v=S.v,s=hypot(v[0],v[1],v[2])*3.6;if(s<80||!(S.st=='air'||S.st=='jump'&&J&&J.f>=2)||cam!=0||CR)return[.5,.5,0];const e=FE.v,k=clamp((s-80)/90),h=S.p[1]-max(0,ht(S.p[0],S.p[2])),o=FE.on;let d=[e[0]*v[0]+e[4]*v[1]+e[8]*v[2],e[1]*v[0]+e[5]*v[1]+e[9]*v[2],e[2]*v[0]+e[6]*v[1]+e[10]*v[2]];if(d[2]>0)d=mul(d,-1);const l=hypot(d[0],d[1])||1e-6,z=(.010+.054*k)*min(1,(s-80)/8)*mix(1,.5,clamp((h-40)/300))*(S.st=="jump"?.45:1);let r=Math.atan2(l,-d[2]);if(o[0]>0)r=Math.tan(min(1.4,r*o[0]))*o[1];else r=min(6,l/max(1e-3,-d[2]));return o[0]>0?[d[0]/l*r/o[2]*.5+.5,d[1]/l*r*.5+.5,z]:[d[0]/l*r/FE.tan[0]*.5+.5,d[1]/l*r/FE.tan[1]*.5+.5,z]};
