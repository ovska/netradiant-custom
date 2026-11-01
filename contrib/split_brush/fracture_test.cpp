// Standalone checks for fracture.cpp (volume conservation, plane orientation, convexity, offsets).
// Not part of the plugin build. Run with:
//   c++ -std=c++17 -O1 -I. contrib/split_brush/fracture_test.cpp contrib/split_brush/fracture.cpp -o /tmp/fracture_test && /tmp/fracture_test
#include "fracture.h"
#include <cstdio>
#include <cmath>
#include <cstdlib>
using namespace fracture;

static double cellVolume(const Cell& c){
	double v=0;
	for(auto& f:c.faces){ Vec3 A; for(size_t i=1;i+1<f.poly.size();++i) A=A+cross(f.poly[i]-f.poly[0],f.poly[i+1]-f.poly[0])*0.5; v+=dot(f.poly[0],A);} return v/3;
}
static std::vector<Plane> boxPlanes(Vec3 lo, Vec3 hi){
	std::vector<Plane> p;
	for(int a=0;a<3;++a){ Plane m; m.n[a]=-1; m.d=-lo[a]; Plane M; M.n[a]=1; M.d=hi[a]; p.push_back(M); p.push_back(m);} return p;
}
static int fails=0;
#define CHECK(c,...) do{ if(!(c)){ printf("FAIL: " __VA_ARGS__); printf("\n"); ++fails; } }while(0)

static void checkResult(const std::vector<Plane>& brush, const Result& r, const char* name, bool expectFullVolume, double brushVol){
	double total=0; int faces=0;
	for(auto& c: r.cells){
		total+=cellVolume(c); faces+=c.faces.size();
		for(auto& f: c.faces){
			// radiant roundtrip
			Vec3 a,b,d; CHECK(polygonPlanePoints(f.poly,a,b,d),"%s: plane points",name);
			Plane rp=planeFromPoints(a,b,d);
			CHECK(dot(rp.n,f.plane.n)>0.9999,"%s: normal flipped/mismatch %f",name,dot(rp.n,f.plane.n));
			CHECK(std::fabs(rp.d-f.plane.d)<0.01 || dot(rp.n,f.plane.n)<0.9999,"%s: d mismatch %f vs %f",name,rp.d,f.plane.d);
			for(auto& g: c.faces) for(auto& v: g.poly) CHECK(dot(f.plane.n,v)-f.plane.d<0.01,"%s: nonconvex",name);
		}
		CHECK(c.faces.size()>=4 && c.faces.size()<=20,"%s: face count %zu",name,c.faces.size());
	}
	printf("%s: cells=%zu placed=%d/%d avg faces=%.2f volume=%.1f (brush %.1f) R=%.1f skippedEmpty=%d\n",name,r.cells.size(),r.seedsPlaced,r.seedsRequested,(double)faces/r.cells.size(),total,brushVol,r.radius,r.skippedEmpty);
	if(expectFullVolume) CHECK(std::fabs(total-brushVol)<brushVol*1e-6,"%s: volume not conserved",name);
}

int main(){
	const char* err;
	{
		auto box=boxPlanes(Vec3(-64,-8,-64),Vec3(64,8,64));
		Params p; p.axis=1; p.count=30; p.center=Vec3(0,0,0);
		Result r; CHECK(fractureBrush(box,p,r,err),"box fail %s",err?err:"");
		checkResult(box,r,"box plain",true,128*16*128);
		// determinism
		Result r2; fractureBrush(box,p,r2,err);
		CHECK(r2.cells.size()==r.cells.size() && cellVolume(r2.cells[0])==cellVolume(r.cells[0]),"nondeterministic");
		p.lloyd=2; Result rl; fractureBrush(box,p,rl,err); checkResult(box,rl,"box lloyd",true,128*16*128);
		for(int n:{2,5,100,300}){ p.lloyd=0; p.count=n; Result rn; CHECK(fractureBrush(box,p,rn,err),"n=%d",n); char nm[32]; snprintf(nm,32,"box n=%d",n); checkResult(box,rn,nm,true,128*16*128);}
	}
	{
		auto box=boxPlanes(Vec3(-64,-8,-64),Vec3(64,8,64));
		Params p; p.axis=1; p.side=1; p.count=40; p.amplitude=6; p.jitter=0.3; p.tiltDegrees=5; p.minThickness=8;
		Result r; CHECK(fractureBrush(box,p,r,err),"crater fail");
		checkResult(box,r,"box crater",false,128*16*128);
		int moved=0; for(auto&c:r.cells){ if(c.offset)++moved; CHECK(c.frontFace>=0,"no front"); Vec3 s; s[1]=1; double lo=1e9,hi=-1e9; for(auto&f:c.faces)for(auto&v:f.poly){lo=std::min(lo,v[1]);hi=std::max(hi,v[1]);} CHECK(hi-lo>=8-1e-3,"thin chunk %f",hi-lo);} printf("moved=%d\n",moved);
		p.amplitude=100; Result rc; fractureBrush(box,p,rc,err); // clamp case
		for(auto&c:rc.cells){ double lo=1e9,hi=-1e9; for(auto&f:c.faces)for(auto&v:f.poly){lo=std::min(lo,v[1]);hi=std::max(hi,v[1]);} CHECK(hi-lo>=8-1e-3,"clamp thin %f",hi-lo);} 
		p.bulge=true; p.amplitude=10; p.tiltDegrees=0; Result rb; CHECK(fractureBrush(box,p,rb,err),"bulge"); 
		double maxY=-1e9; for(auto&c:rb.cells)for(auto&f:c.faces)for(auto&v:f.poly)maxY=std::max(maxY,v[1]); printf("bulge max y=%.2f\n",maxY); CHECK(maxY>8.5,"no bulge");
		p.holeRadius=30; Result rh; fractureBrush(box,p,rh,err); printf("hole skipped=%d\n",rh.skippedHole); CHECK(rh.skippedHole>0,"no hole");
		// negative side
		p.side=-1; p.bulge=false; Result rn; CHECK(fractureBrush(box,p,rn,err),"neg side");
		double minY=1e9; for(auto&c:rn.cells)for(auto&f:c.faces)for(auto&v:f.poly)minY=std::min(minY,v[1]);
		printf("neg side min y=%.2f\n",minY);
	}
	{
		// Non-box: hexagonal prism along Z with a chamfered top, plus wall axis Z
		std::vector<Plane> hex;
		for(int i=0;i<6;++i){ double a=i*3.14159265358979/3; Plane p; p.n=Vec3(cos(a),sin(a),0); p.d=64; hex.push_back(p);} 
		Plane t; t.n=Vec3(0,0,1); t.d=8; hex.push_back(t); Plane b; b.n=Vec3(0,0,-1); b.d=8; hex.push_back(b);
		Plane ch; double q=std::sqrt(0.5); ch.n=Vec3(q,0,q); ch.d=64*q+8*q-6; hex.push_back(ch);
		Params p; p.axis=2; p.count=1; Result one; CHECK(fractureBrush(hex,p,one,err),"hex one");
		double vol=cellVolume(one.cells[0]);
		p.count=25; p.center=Vec3(10,10,0); Result r; CHECK(fractureBrush(hex,p,r,err),"hex fail");
		checkResult(hex,r,"hex chamfer",true,vol);
		p.amplitude=3; p.tiltDegrees=4; Result r3; CHECK(fractureBrush(hex,p,r3,err),"hex offset"); checkResult(hex,r3,"hex offset",false,vol);
	}
	{
		// Full 3D fracture: volume must be conserved with no gap, shrink with a gap, and cells must stay convex.
		auto cube=boxPlanes(Vec3(-64,-64,-64),Vec3(64,64,64));
		const double cubeVol=128.0*128*128;
		for(int dist=0;dist<2;++dist){
			Params3D q; q.count=40; q.distribution=dist?Distribution::Uniform:Distribution::OriginWeighted; q.origin=Vec3(20,-10,30); q.lloyd=dist?1:0;
			Result r; CHECK(fractureBrush3D(cube,q,r,err),"3d fail %s",err?err:"");
			char nm[40]; snprintf(nm,40,"3d cube %s",dist?"uniform+lloyd":"origin");
			checkResult(cube,r,nm,true,cubeVol);
			Result r2; fractureBrush3D(cube,q,r2,err); CHECK(r2.cells.size()==r.cells.size() && cellVolume(r2.cells[0])==cellVolume(r.cells[0]),"3d nondeterministic");
			if(!dist){ // density gradient: cells near the origin should be smaller than far ones
				double nearV=1e18,farV=0; for(auto&c:r.cells){ double v=cellVolume(c); nearV=std::min(nearV,v); farV=std::max(farV,v);} printf("3d volume range %.0f .. %.0f\n",nearV,farV); CHECK(farV>2*nearV,"no gradient");
			}
		}
		Params3D g; g.count=30; g.gap=2; Result rg; CHECK(fractureBrush3D(cube,g,rg,err),"3d gap");
		double tot=0; for(auto&c:rg.cells) tot+=cellVolume(c); printf("3d gap volume %.0f of %.0f\n",tot,cubeVol); CHECK(tot<cubeVol*0.99 && tot>cubeVol*0.5,"gap volume");
		// outer faces must not move: max extent still reaches the cube boundary
		double maxX=-1e9; for(auto&c:rg.cells)for(auto&f:c.faces)for(auto&v:f.poly)maxX=std::max(maxX,v[0]); CHECK(std::fabs(maxX-64)<1e-6,"outer face moved %f",maxX);
		// non-box, 100 seeds
		std::vector<Plane> hex; for(int i=0;i<6;++i){ double a=i*3.14159265358979/3; Plane p; p.n=Vec3(cos(a),sin(a),0); p.d=64; hex.push_back(p);} Plane t; t.n=Vec3(0,0,1); t.d=40; hex.push_back(t); Plane b; b.n=Vec3(0,0,-1); b.d=40; hex.push_back(b);
		Params3D h; h.count=100; h.lloyd=2; Result one; Params3D o; o.count=1; fractureBrush3D(hex,o,one,err); double hv=cellVolume(one.cells[0]);
		Result rh; CHECK(fractureBrush3D(hex,h,rh,err),"3d hex"); checkResult(hex,rh,"3d hex100",true,hv);
		Params3D huge; huge.gap=500; Result rz; CHECK(!fractureBrush3D(cube,huge,rz,err),"huge gap should fail");
	}
	{
		// Subdivide: even grid, volume conserved, gap shrinks cells but never the outer faces.
		auto box=boxPlanes(Vec3(-64,-8,-96),Vec3(64,8,96));
		SubdivideParams q; q.axis=1; q.divisions[0]=4; q.divisions[2]=6;
		Result r; CHECK(subdivideBrush(box,q,r,err),"subdivide");
		CHECK(r.cells.size()==24,"cell count %zu",r.cells.size());
		checkResult(box,r,"subdivide 4x6",true,128*16*192);
		for(auto&c:r.cells) CHECK(c.faces.size()==6,"subdivide cell faces %zu",c.faces.size());
		q.gap=1; Result rg; CHECK(subdivideBrush(box,q,rg,err),"subdivide gap");
		double minX=1e9,maxX=-1e9,maxY=-1e9; double tot=0; for(auto&c:rg.cells){tot+=cellVolume(c); for(auto&f:c.faces)for(auto&v:f.poly){minX=std::min(minX,v[0]);maxX=std::max(maxX,v[0]);maxY=std::max(maxY,v[1]);}}
		CHECK(std::fabs(minX+64)<1e-6&&std::fabs(maxX-64)<1e-6&&std::fabs(maxY-8)<1e-6,"outer faces moved %f %f %f",minX,maxX,maxY);
		// cell 32x48: inset 1 on shared sides; corner cells lose on 2 sides, middle on 4 -> volume must be lower
		CHECK(tot<128.0*16*192 && tot>128.0*16*192*0.9,"gap volume %f",tot);
		// non-box: hex prism, wall axis Z, drops cells outside
		std::vector<Plane> hex; for(int i=0;i<6;++i){ double a=i*3.14159265358979/3; Plane p; p.n=Vec3(cos(a),sin(a),0); p.d=64; hex.push_back(p);} Plane t; t.n=Vec3(0,0,1); t.d=8; hex.push_back(t); Plane b2; b2.n=Vec3(0,0,-1); b2.d=8; hex.push_back(b2);
		SubdivideParams h; h.axis=2; h.divisions[0]=5; h.divisions[1]=5; Result one; Params3D o; o.count=1; fractureBrush3D(hex,o,one,err); double hv=cellVolume(one.cells[0]);
		Result rh; CHECK(subdivideBrush(hex,h,rh,err),"subdivide hex"); checkResult(hex,rh,"subdivide hex",true,hv);
		SubdivideParams one1; one1.axis=1; Result r1; CHECK(subdivideBrush(box,one1,r1,err) && r1.cells.size()==1,"1x1 should return the brush");
	}
	printf(fails?"%d FAILURES\n":"all ok\n",fails);
	return fails?1:0;
}
