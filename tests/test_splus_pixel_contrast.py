import unittest
import tempfile
from pathlib import Path

from static_agent_training.experimental import oriented_light_grid as world


class PixelContrastTests(unittest.TestCase):
    def test_direction_and_contrast(self):
        def pack(readings):
            return sum(x << (15-3*i) for i,x in enumerate(readings))
        current=pack([1,1,3,3,5,5])
        target=pack([2,0,4,2,6,4])
        value=world.pixel_contrast_signal(current,target)
        self.assertEqual(world.pixel_contrast_signal(current,current),0)
        codes=[sum(((value >> (23-6*j-i))&1) << (3-j) for j in range(4)) for i in range(6)]
        self.assertEqual(codes,[9,6,8,4,10,5])

    def test_gpu_measurements_and_goal_equivalence(self):
        import cupy as cp
        path=Path(__file__).resolve().parents[1]/'static_agent_training/native/agent_s_plus_learning_cooperative.cu'
        views=world.pixel_eye_measurements()
        flags=['SPLUS_LIGHT_GRID','SPLUS_LIGHT_ORIENTED','SPLUS_LIGHT_DELTA',
               'SPLUS_LIGHT_PIXELS','SPLUS_LIGHT_PIXEL_REGIONS','SPLUS_PIXEL_CONTRAST']
        code=''.join(f'#define {flag} 1\n' for flag in flags)
        code+='#define LIGHT_VALUES '+','.join(map(str,views))+'\n'
        code+='#define REGMAX 24\n#define QMAX 8\n#define CHAINS_PER_REGION 4\n#define TRACE 0\n'
        code+=path.read_text()
        code+="""
extern "C" __global__ void audit(int *out){
 int i=blockIdx.x,j=threadIdx.x;
 out[324*i+j]=observation(i,j)|(int(reached(i,j))<<24);
}
"""
        out=cp.empty((324,324),dtype=cp.int32)
        cp.RawKernel(code,'audit',options=('--std=c++17',))((324,),(324,),(out,))
        actual=out.get()
        for i,a in enumerate(views):
            for j,b in enumerate(views):
                v=world.pixel_contrast_signal(a,b)
                self.assertEqual(v==0,a==b)
                self.assertEqual(actual[i,j],v | ((a==b)<<24))

    def test_six_region_training_and_resume(self):
        from static_agent_training.experimental.agent_s_plus_training import run
        from static_agent_training.experimental.agent_z_experiment import read_z_artifact
        with tempfile.TemporaryDirectory() as folder:
            args=dict(directory=folder,seed=11,population=4,episodes=8,environment=world.PIXEL_CONTRAST,
                      sensory_regions=6,chains_per_region=4,backend='gpu',learning='global',evidence_clock='local')
            run(**args,generations=1)
            run(**args,generations=2,resume=True)
            ck=read_z_artifact(Path(folder)/'checkpoint.json.gz')
            self.assertEqual(ck['settings']['environment'],world.PIXEL_CONTRAST)
            self.assertEqual(len(ck['history']),2)
            self.assertGreater(ck['history'][0]['predictions'],0)
