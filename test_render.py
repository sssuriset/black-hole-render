"""Compile the shader from index.html and compare vacuum ray fate to theory.

Optional EGL/OpenGL test (Mesa llvmpipe works). The browser remains
dependency-free. No external bh.frag file is needed.
"""
from pathlib import Path
import argparse
import json
import math
import re
import moderngl
import numpy as np
from PIL import Image
from geodesics import shadow_angle

ROOT = Path(__file__).resolve().parent


def shader_sources():
    html = (ROOT/"index.html").read_text()
    return tuple(re.search(r"const "+name+r" = `(.*?)`;",html,re.S).group(1)
                 for name in ("VERT","FRAG"))


def camera(r, incl_deg, fov_deg, width, height):
    th=math.radians(incl_deg)
    pos=np.array([r*math.sin(th),0.,r*math.cos(th)])
    fwd=-pos/np.linalg.norm(pos)
    right=np.cross(fwd,[0.,0.,1.]);right/=np.linalg.norm(right)
    up=np.cross(right,fwd)
    return pos,fwd,right,up,math.tan(math.radians(fov_deg)/2),width/height


class Renderer:
    def __init__(self):
        self.ctx=moderngl.create_context(standalone=True,backend="egl")
        vert,frag=shader_sources()
        self.prog=self.ctx.program(vertex_shader=vert,fragment_shader=frag)
        self.vbo=self.ctx.buffer(np.array([-1,-1,3,-1,-1,3],dtype="f4").tobytes())
        self.vao=self.ctx.vertex_array(self.prog,[(self.vbo,"2f","p")])

    def render(self,width,height,r=30.,incl=85.,fov=45.,time=0.,gr=1,steps=1024,diagnostic=False):
        pos,fwd,right,up,thf,aspect=camera(r,incl,fov,width,height)
        tex=self.ctx.texture((width,height),4)
        fbo=self.ctx.framebuffer(color_attachments=[tex])
        fbo.use();self.ctx.viewport=(0,0,width,height)
        values=dict(uRes=(width,height),uCamPos=tuple(pos),uCamFwd=tuple(fwd),uCamRight=tuple(right),
                    uCamUp=tuple(up),uTanHalfFov=thf,uAspect=aspect,uRcam=r,uRin=6.,uRout=20.,
                    uExposure=.65,uTime=time,uSpin=1.,uUEscape=1/max(4*r,400.),
                    uMaxSteps=steps,uGRShade=gr,uDiagnostic=int(diagnostic))
        for key,value in values.items(): self.prog[key].value=value
        self.vao.render()
        pixels=np.frombuffer(fbo.read(components=3,alignment=1),dtype=np.uint8).reshape(height,width,3)[::-1].copy()
        fbo.release();tex.release()
        return pixels


def check_shadow(renderer, output, r=30., width=480,height=300,fov=45.):
    img=renderer.render(width,height,r=r,fov=fov,steps=1024,diagnostic=True)
    captured=(img[:,:,0]>200)&(img[:,:,1]<10)&(img[:,:,2]<10)
    escaped=(img[:,:,1]>200)&(img[:,:,0]<10)&(img[:,:,2]<10)
    unresolved=(img[:,:,2]>200)&(img[:,:,0]<10)&(img[:,:,1]<10)
    assert np.all(captured|escaped|unresolved), "Noncategorical pixels in ray-fate mode"
    y,x=np.indices((height,width))
    radial_pixels=np.hypot(x+.5-width/2,y+.5-height/2)
    expected_px=math.tan(shadow_angle(r))*height/(2*math.tan(math.radians(fov)/2))
    expected=radial_pixels<expected_px
    far=abs(radial_pixels-expected_px)>1.5
    mismatched=np.count_nonzero(far&(captured!=expected)&~unresolved)
    unresolved_far=np.count_nonzero(far&unresolved)
    measured_px=captured[height//2].sum()/2
    Image.fromarray(img).save(output/"ray_fate.png")
    assert abs(measured_px-expected_px)<=1.5,"Measured shadow radius does not match theory"
    assert mismatched==0,"Capture/escape disagreement away from the discretized shadow edge"
    assert unresolved_far==0,"Unexpected unresolved rays away from shadow boundary"
    return dict(camera_radius_rg=r,width=width,height=height,analytic_radius_px=expected_px,
                measured_radius_px=float(measured_px),mismatched_away_from_boundary=int(mismatched),
                unresolved_pixels=int(unresolved.sum()),unresolved_away_from_boundary=int(unresolved_far),
                tolerance_px=1.5)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    output=parser.parse_args().output;output.mkdir(parents=True,exist_ok=True)
    renderer=Renderer()
    print("Compiled inline shader on",renderer.ctx.info["GL_RENDERER"],flush=True)
    report=check_shadow(renderer,output)
    print(json.dumps(report,indent=2),flush=True)
    # Render comparison from identical rays, changing only the shading.
    shaded=renderer.render(640,360,time=0.,gr=1)
    unshaded=renderer.render(640,360,time=0.,gr=0)
    Image.fromarray(shaded).save(output/"black_hole.png")
    Image.fromarray(unshaded).save(output/"shading_off.png")
    delta=float(np.abs(shaded.astype(float)-unshaded.astype(float)).mean())
    assert delta>0.1,"Shading toggle did not change the rendered image"
    short=renderer.render(480,300,diagnostic=True,steps=128)
    short_unresolved=int(np.count_nonzero(short[:,:,2]>200))
    assert short_unresolved>report["unresolved_pixels"],"Step-budget diagnostic did not respond"
    report.update(renderer=renderer.ctx.info["GL_RENDERER"],shading_mean_absolute_rgb_delta=delta,
                  unresolved_at_128_steps=short_unresolved)
    (output/"render_checks.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Shading comparison mean absolute RGB difference:",delta)
    print("Unresolved rays with 128 steps:",short_unresolved)
    print("Render checks passed")


if __name__=="__main__":
    main()
