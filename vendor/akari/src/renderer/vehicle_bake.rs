// Orthographic z-buffer bake for opaque vehicles and alpha-tested trees. Produces exactly the channels
// consumed by Akari's depth impostor shader, with the alpha channel marking paint or leaf transmission.
impl Renderer{
 fn rigid_atlas(&self,info:&ImpInfoGpu,meshes:&[MeshData],maps:&[&crate::textures::TexSource])->Baked {
    let (sx,sy)=((info.res&65535) as usize,(info.res>>16) as usize);
    let size=GRID as usize;
    let (w,h)=(sx*size,sy*size);
    let mut alb=vec![0u8;w*h*4];
    let mut nrm=alb.clone();
    let mut dep=alb.clone();
    let mut vis=alb.clone();
    let mut zbuf=vec![f32::NEG_INFINITY;w*h];
    let c=Vec3::from_array(info.center_radius[..3].try_into().unwrap());
    let byte=|v:f32| (v.clamp(0.,1.)*255.).round() as u8;
    for iy in 0..size{for ix in 0..size{
        let x=(ix+iy) as f32/(size-1) as f32-1.;
        let z=(ix as f32-iy as f32)/(size-1) as f32;
        let f=Vec3::new(x,1.-x.abs()-z.abs(),z).normalize();
        let r=if f.y.abs()>0.999{Vec3::NEG_Z}else{Vec3::Y}.cross(f).normalize();
        let u=f.cross(r);
        for (part,mesh) in meshes.iter().enumerate(){
            let mat=&self.materials[mesh.material.unwrap().0 as usize];
            let [a,b,d,_]=mat.base_color;
            let rgba=[byte(a.sqrt()),byte(b.sqrt()),byte(d.sqrt()),if mat.flags&32768!=0{255}else{0}];
            let positions:Vec<_>=mesh.positions.iter().map(|p|{
                let q=Vec3::from_array(*p)-c;
                Vec3::new((0.5+0.5*q.dot(r)/info.frame[0])*sx as f32,(0.5+0.5*q.dot(u)/info.frame[1])*sy as f32,q.dot(f)/info.center_radius[3])
            }).collect();
            for tri in mesh.indices.chunks_exact(3){
                let [i,j,k]=[tri[0] as usize,tri[1] as usize,tri[2] as usize];
                let (a,b,d)=(positions[i],positions[j],positions[k]);
                let lo=a.min(b).min(d).floor().max(Vec3::ZERO);
                let hi=a.max(b).max(d).ceil();
                let (e,g)=(b-a,d-a);
                let det=e.x*g.y-e.y*g.x;
                if det.abs()<1e-6{continue}
                for y in lo.y as usize..(hi.y as usize).min(sy){
                    for x in lo.x as usize..(hi.x as usize).min(sx){
                        let (dx,dy)=(x as f32+0.5-a.x,y as f32+0.5-a.y);
                        let l=(dx*g.y-dy*g.x)/det;
                        let m=(e.x*dy-e.y*dx)/det;
                        if l<0. || m<0. || l+m>1.{continue;}
                        let t=a.z+e.z*l+g.z*m;
                        let index=(iy*sy+y)*w+ix*sx+x;
                        if t<=zbuf[index]{continue}
                        let rgba=if let Some(crate::textures::TexSource::Rgba(width,height,pixels))=maps.get(part).copied(){
                            let interp=|p:f32,q:f32,r:f32| p+(q-p)*l+(r-p)*m;
                            let coord=|axis:usize,n:u32|{
                                let uv=interp(mesh.uvs[i][axis],mesh.uvs[j][axis],mesh.uvs[k][axis]);
                                ((uv.rem_euclid(1.)*n as f32) as u32).min(n-1)
                            };
                            let offset=((coord(1,*height)*width+coord(0,*width))*4)as usize;
                            let leafy=mat.flags&4!=0;
                            if leafy && pixels[offset+3]<110{continue}
                            let channel=|q:usize|{
                                let tint=interp(mesh.colors[i][q],mesh.colors[j][q],mesh.colors[k][q]);
                                byte((pixels[offset+q] as f32/255.).powf(1.1)*tint.max(0.).sqrt())
                            };
                            [channel(0),channel(1),channel(2),if leafy{255}else{0}]
                        }else{rgba};
                        zbuf[index]=t;
                        let norm=|id:usize|Vec3::from_array(mesh.normals[id]);
                        let mut n=norm(i)*(1.-l-m)+norm(j)*l+norm(k)*m;
                        if n.dot(f)<0.{n= -n;}
                        n/=n.abs().element_sum().max(1e-6);
                        let (nx,nz)=if n.y<0.{((1.-n.z.abs())*n.x.signum(),(1.-n.x.abs())*n.z.signum())}else{(n.x,n.z)};
                        let ix4=index*4;
                        alb[ix4..ix4+4].copy_from_slice(&rgba);
                        nrm[ix4..ix4+4].copy_from_slice(&[byte(nx*0.5+0.5),byte(nz*0.5+0.5),0,255]);
                        dep[ix4..ix4+4].copy_from_slice(&[byte(t*0.5+0.5),255,0,255]);
                        vis[ix4..ix4+4].copy_from_slice(if maps.is_empty(){&[230,255,236,255]}else{&[184,158,195,255]});
                    }
                }
            }
        }
    }}
    let (w,h)=(w as u32,h as u32);
    let chain=mip_chain(w,h,alb,nrm,dep,info.mips);
    let vs=vis_mips(&chain,vis);
    let mut levels:[Vec<Vec<u8>>;4]=Default::default();
    for ((lw,lh,a,n,d),v) in chain.iter().zip(&vs){
      for (i,data) in [a,n,d,v].into_iter().enumerate(){levels[i].push(encode_parallel(*lw,*lh,data,i==1||i==2));}
    }
    Baked{info:*info,w,h,levels}
 }
}
