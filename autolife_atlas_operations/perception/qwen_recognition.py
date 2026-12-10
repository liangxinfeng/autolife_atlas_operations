"""Local Qwen proposals. The same RGB frame supplies every SAM mask."""
from autolife_atlas_operations.bundle_layout import location
import json
import io
import os
from pathlib import Path
import socket
import subprocess
import threading
import sys
import time

import cv2
import numpy as np
import requests
from PIL import Image

from .core import crop_object
from .perception import duplicate_mask
from .qwen_rules import ask, structured, review_image


class LocalQwen:
    def __init__(self, root):
        self.root = Path(root)
        self.interaction = False
        self.loaded_interaction = None
        self.proc = None
        self.endpoint = ''
        self.warmup = None
        self.notes = []

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        if self.warmup is not None:
            self.warmup.join(timeout=1)
            self.warmup = None

    def start(self):
        if self.proc is not None and self.proc.poll() is None and self.loaded_interaction == self.interaction:
            return
        self.close()
        if self.interaction:
            assets = location(self.root, 'models/qwen3.5-4b')
            model = assets / 'Qwen3.5-4B-Q4_K_M.gguf'
            projector = assets / 'mmproj-Qwen3.5-4B-Q8_0.gguf'
            options = ['-ngl', '99', '-t', '8',
                       '--chat-template-kwargs', '{"enable_thinking":false}',
                       '--reasoning-budget', '0']
        else:
            assets = location(self.root, 'models/qwen3-vl-4b')
            model = assets / 'Qwen3VL-4B-Instruct-Q4_K_M.gguf'
            projector = assets / 'mmproj-Qwen3VL-4B-Instruct-F16.gguf'
            options = ['-ngl', '99']
        exe = assets / 'bin' / 'llama-server'
        for path in (exe, model, projector):
            if not path.is_file():
                raise ValueError(f'Qwen 缺少本地模型或运行文件：{path.name}')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ)
        env['LD_LIBRARY_PATH'] = str(exe.parent) + ':' + env.get('LD_LIBRARY_PATH', '')
        icd = '/usr/share/vulkan/icd.d/nvidia_icd.json'
        if Path(icd).exists():
            env.setdefault('VK_DRIVER_FILES', icd)
        self.endpoint = f'http://127.0.0.1:{port}'
        self.model_name = model.name
        self.proc = subprocess.Popen([
            'setpriv', '--pdeathsig', 'TERM', '--', str(exe), '--host', '127.0.0.1',
            '--port', str(port), '-m', str(model), '--mmproj', str(projector),
            *options, '-c', '4096', '-np', '1', '-a', 'qwen-test'],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + (120 if self.interaction else 45)
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError('Qwen 服务退出，请检查视觉日志和显存')
                try:
                    if requests.get(self.endpoint + '/health', timeout=.5).ok:
                        self.loaded_interaction = self.interaction
                        return
                except requests.ConnectionError:
                    pass
                time.sleep(.15)
            raise TimeoutError('Qwen 本地启动超时')
        except BaseException:
            self.close()
            raise

    def prepare(self):
        """Prime the same 16:9 image path as the head camera outside the scan."""
        self.start()
        if self.warmup is not None:
            return
        endpoint, proc = self.endpoint, self.proc
        def first_image():
            try:
                content = io.BytesIO()
                Image.new('RGB',(960,540),(120,120,120)).save(content,'JPEG')
                ask(endpoint,'Reply OK.',content.getvalue(),max_tokens=16)
            except (requests.RequestException, ValueError) as exc:
                if proc.poll() is None:
                    print('Qwen 图像预热：'+str(exc),file=sys.stderr)
        self.warmup = threading.Thread(target=first_image, name='qwen-image-warmup', daemon=True)
        self.warmup.start()

    def boxes(self, data, instruction):
        text = ('Locate '+instruction+'. Enclose the entire visible outline of each separate object, including ends and edges. Do not box just a logo, label, pattern or fold. '
                'Coordinates 0–1000, top-left to bottom-right. Use compact JSON '
                '{"items":[{"name":"short English noun","bbox_2d":[left,top,right,bottom]}]}. '
                'Return an empty items array when absent.')
        raw = structured(self.endpoint,text,data,'B',self.notes)
        rows = raw.get('items') if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            return []
        result = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            box = row.get('bbox_2d')
            if (isinstance(box, list) and len(box)==4 and
                    all(type(v) in (float,int) and 0<=v<=1000 for v in box)
                    and box[0]<box[2] and box[1]<box[3] and row.get('name')):
                result.append((str(row['name']), np.asarray(box, dtype=float)/1000))
        return result

    def review_protected_items(self, data, items, w, h, belongings_prompt):
        """Use the full scene to recognize intact belongings before selecting a SAM mask."""
        targets = [item for item in items if item['cleanup']['decision'] == 'CLEAR']
        if not targets:
            return
        start = len(self.notes)
        regions = self.boxes(data, 'the intact tabletop tissue dispenser (抽纸盒、整包抽纸), '
                             'usually showing a dispensing opening or white tissue sheet on top. '
                             'Return the whole dispenser')
        belongings = self.boxes(data, belongings_prompt)
        import re
        protected = r'\b(?:umbrellas?|parasols?|remotes?|controllers?|(?:key\s*|room\s+|hotel\s+)cards?|pens?|stylus)\b|雨伞|折叠伞|遥控器|房卡'
        regions.extend((name,box) for name,box in belongings if re.search(protected,name,re.I))
        if self.notes[start:] or any(note.get('finish')=='service_unavailable' for note in self.notes):
            for item in targets:
                item['cleanup'].update(decision='REVIEW',reason='整件物品复核未完成')
            return
        for name, bounds in regions:
            left, top, right, bottom = np.rint(bounds * [w,h,w,h]).astype(int)
            for item in targets:
                mask = item['mask']
                # Mere contact at the edge of a box does not make a loose scrap a supply.
                if 2 * np.count_nonzero(mask[top:bottom,left:right]) > np.count_nonzero(mask):
                    item['cleanup'].update(decision='KEEP',reason='整件物品应保留：'+name)

    def object_at_point(self, rgb, data, point, name):
        """Keep small details in a close-up and recover objects cut by its edges."""
        h,w=rgb.shape[:2]
        x,y=point
        half=max(32,round(min(w,h)*.16))
        a,b=max(0,int(x)-half),max(0,int(y)-half)
        c,d=min(w,int(x)+half),min(h,int(y)+half)
        buf=io.BytesIO()
        Image.fromarray(rgb[b:d,a:c]).save(buf,'JPEG',quality=94)
        patch=buf.getvalue()
        def nearest(regions, bounds):
            origin=np.asarray(bounds[:2]);size=np.asarray(bounds[2:])-origin
            choices=[]
            for _, normalized in regions:
                box=(normalized.reshape(2,2)*size+origin).reshape(4)
                distance=np.linalg.norm(np.maximum(np.maximum(box[:2]-point,point-box[2:]),0))
                if distance<=max(6,min(w,h)*.025):
                    centre=np.linalg.norm((box[:2]+box[2:])/2-point)
                    choices.append((distance,centre,box))
            return min(choices,key=lambda v:v[:2])[2] if choices else None
        box=nearest(self.boxes(patch,'the '+name+' nearest the middle of this crop'),[a,b,c,d])
        clipped=(box is None or (a>0 and box[0]<=a+4) or (b>0 and box[1]<=b+4)
                 or (c<w and box[2]>=c-4) or (d<h and box[3]>=d-4))
        if clipped:
            full=nearest(self.boxes(data,'all individual visible instances of '+name),[0,0,w,h])
            if full is not None:box=full
        return box,patch

    def proposals(self, perception, frame, mode, prompt, cleanup=None):
        self.notes=[]
        try:self.start()
        except (OSError,ValueError,RuntimeError) as exc:
            self.notes.append(dict(stage='start',finish='service_unavailable',error=str(exc)[:200]))
            if cleanup is not None:cleanup.update(table_confirmed=False,table_boxes=[])
            return []
        if self.warmup is not None:
            self.warmup.join()
        segmenter = perception.segmenter
        rgb = cv2.cvtColor(frame['image'], cv2.COLOR_BGR2RGB)
        h,w = rgb.shape[:2]
        picture = Image.fromarray(rgb)
        picture.thumbnail((960,720))
        buf = io.BytesIO()
        picture.save(buf, 'JPEG', quality=92)
        data = buf.getvalue()
        proposals = []
        if cleanup is not None:
            rules=json.loads((location(perception.root, 'config/qwen_cleanup_rules.json')).read_text(encoding='utf8'))
            report = review_image(data, self.endpoint, rules,self.notes)
            table=report['table_box']
            cleanup['table_confirmed']=table is not None
            cleanup['table_boxes']=[(np.asarray(table)*[w,h,w,h]/1000).tolist()] if table else []
            cleanup['excluded_table_labels']=[]
            for item in report['items']:
                # Re-localize *this* object in a local image. The proposal point
                # can land on bare tabletop beside a thin or curved scrap.
                x,y = np.asarray(item['point']) / 1000 * [w,h]
                box,patch=self.object_at_point(rgb,data,np.array([x,y]),item['name'])
                if box is not None:
                    decision=item['decision']
                    if decision=='CLEAR' and not cleanup.get('open_waste',True):
                        allowed=cleanup.get('types',[])
                        answer=structured(self.endpoint,
                            'The object near the center is '+item['name']+'. Which exact allowed disposal category '
                            'fits its appearance? Choose from '+str(allowed)+'. Return JSON {"category":"exact option"} '
                            'or {"category":null} for no match.',patch,'C',self.notes)
                        if not isinstance(answer,dict) or answer.get('category') not in allowed:
                            decision='REVIEW'
                    proposals.append((item['name'],box,decision))
        else:
            scope = prompt or perception.cfg.get('qwen_prompts',{}).get(mode)
            if scope:
                scope += '. Include every separate matching instance, even when several objects share a name'
            elif mode=='beverages':
                scope='every individual beverage bottle, cup, mug and can'
            else:
                scope=('each distinct item on this tabletop. Inventory the surface systematically including all objects '
                       'regardless of size, including small loose pieces of paper and narrow strips. Give each separate '
                       'object its own precise name and box, even when multiple have the same name. Omit the tabletop and furniture')
            for name,box in self.boxes(data,scope):
                proposals.append((name,box*[w,h,w,h],None))
        if not proposals:
            return []
        inputs = segmenter.sam_processor(images=rgb,input_boxes=[[p[1].tolist() for p in proposals]],
                                         return_tensors='pt').to(segmenter.device)
        with segmenter.torch.inference_mode():
            outputs = segmenter.sam(**inputs,multimask_output=True)
        masks = segmenter.sam_processor.post_process_masks(outputs.pred_masks.detach().cpu(),inputs['original_sizes'])[0]
        items = []
        from .visual_box_selection import rank_box_masks
        qualities=outputs.iou_scores.detach().cpu().numpy().reshape(len(proposals),-1)
        for (name,box,decision),variants,scores in zip(proposals,masks,qualities):
            try:
                _,mask,quality=rank_box_masks(variants.numpy(),scores,box,quality_min=-np.inf,
                                              min_pixels=1,min_inside=.5)[0]
            except ValueError:
                continue
            ys,xs=np.nonzero(mask)
            actual=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
            if duplicate_mask(mask,actual,items):
                continue
            item = dict(semantic_label=name,box=actual,mask=mask,crop=crop_object(frame['image'],mask),
                        source='qwen_sam2',mask_score=float(quality))
            if decision:
                reason = {'CLEAR':'','REVIEW':'物品用途待确认','KEEP':'判断为保留物品'}[decision]
                item['cleanup'] = dict(kind=name,reason=reason,on_table=True,source='qwen',decision=decision,box=actual)
            items.append(item)
        if cleanup is not None:
            self.review_protected_items(data, items, w, h, rules['P'])
        return items

