"""Translate intent into a complete sequence of supported physical effects before dispatch."""
import json
import re

from ..qwen_rules import TEXT, array, ask, either, obj


class InstructionError(ValueError):
    """A text plan requires clarification; retrying the same movement cannot repair it."""


LANGUAGE_PROMPT = """把用户要求分解成按顺序执行的子任务。只列物理结果，一个物品一次搬运一项。不看图，不猜现场实例，不列识别/开合爪等中间步骤。
【结果】取出、拿起或提走后未指定放置点 = 手中（物品可以是篮子本体）。放入开口 = 容器内。搁到桌、托盘或垫面 = 支撑面上。不用知道容器编号。
【角色】物品=被搬动的实物及它的颜色、方位、状态。来源容器只指原先装着该物品的容器，未说明、在桌上都填空。目的地保留指代，不能把「另一只」改成原来的。多个不同物品互不继承来源。先取再放在同一子任务表达。要拿已装东西的筐，物品是整个筐。
【数量】明确数量照填。特指或普通单件为1。全、逐件、清理一类垃圾为0（所有匹配物）。不用枚举未知的物品。并列的不同种类各写一项。
【执行手】每个动作单独填执行手：明确要求由哪只手做就写左手或右手，其余写自动。手边、左右方位属于物品位置。部位只填被拿物体上明确要求夹的部件，不能填机械臂、物品全名或另一件东西。
【限制】只有用户明确指定额外动作方式，如翻转桶倒出东西、隔空抛掷、横置、推拉、悬挂、放在指定标记点，才写其他。普通“垃圾丢进筐”用抓放。缺少上下文的代词且没有物品或目标描述，填需澄清。保留项写保留数组，只有明确夹取部位才填部位。要求保留、留在原处的物品只写入保留，不列为动作。
按下面格式输出，未提到的描述用空字符串：
把袋子里的钳子拿出来 → {"保留":[],"动作":[{"物品":"钳子","来源容器":"袋子","目的地":"","件数":1,"执行手":"自动","部位":"","未支持要求":"","结果":"手中"}]}
把那个筐提起来 → {"保留":[],"动作":[{"物品":"筐","来源容器":"","目的地":"","件数":1,"执行手":"自动","部位":"","未支持要求":"","结果":"手中"}]}
桌边的废料扔进箱里，工牌留着 → {"保留":["工牌"],"动作":[{"物品":"桌边的废料","来源容器":"","目的地":"箱","件数":0,"执行手":"自动","部位":"","未支持要求":"","结果":"容器内"}]}
把勺子从盒中取出搁在边桌 → {"保留":[],"动作":[{"物品":"勺子","来源容器":"盒","目的地":"边桌","件数":1,"执行手":"自动","部位":"","未支持要求":"","结果":"支撑面上"}]}
把盒子整个倒过来，倒出螺钉 → {"保留":[],"动作":[{"物品":"盒子","来源容器":"","目的地":"","件数":1,"执行手":"自动","部位":"","未支持要求":"翻转盒子倾倒螺钉","结果":"其他"}]}
把那个挪到那里 → {"保留":[],"动作":[{"物品":"","来源容器":"","目的地":"","件数":1,"执行手":"自动","部位":"","未支持要求":"所指物品与位置","结果":"需澄清"}]}
把长瓶横过来摆到箱里 → {"保留":[],"动作":[{"物品":"长瓶","来源容器":"","目的地":"箱","件数":1,"执行手":"自动","部位":"","未支持要求":"横置长瓶","结果":"其他"}]}
左手夹起水瓶，右手夹起杯子 → 水瓶的执行手=左手、杯子的执行手=右手；两个部位均为空。右手捏住杯子的把手 → 执行手=右手，部位=把手。
第一个物品进筐，再把第二个也放刚才那个 = 接收同一实物。第一件进筐，第二件换一只筐放 = 来源均空，接收不同实物。靠门、左侧等形容物品的词写进物品名称。
把瓶中的豆子全倒入锅，而不是把豆子逐粒夹入 → 需要倾倒动作。把某物摆在某个指定点 → 需要定点放置。把东西放在桌上 → 普通平面放置。
用户原话："""

EFFECTS={'容器内':'inside','手中':'held','支撑面上':'on'}
STEP_SCHEMA=obj(物品=TEXT,来源容器=TEXT,目的地=TEXT,件数={'type':'integer','minimum':0},
                执行手=either('自动','左手','右手'),部位=TEXT,未支持要求=TEXT,结果=either(*EFFECTS,'其他','需澄清'))
PLAN_SCHEMA=obj(保留=array(TEXT),动作=array(STEP_SCHEMA))


ARM_NAMES={'左手':'left','左臂':'left','右手':'right','右臂':'right'}


def contact_part(item, value):
    """A contact must describe a part of the target, not the executor or the whole target."""
    part=(value or '').strip()
    if not part or part in ARM_NAMES or part in ('left','right') or part==item.strip():
        return ''
    return part


def available_for(available, requested):
    return [side for side in available if not requested or side==requested]


def compile_plan(reply):
    """Compile final physical relations, keeping user descriptions for live grounding."""
    keep=reply['保留']
    steps=[]
    if not isinstance(keep,list) or not all(isinstance(k,str) and k.strip() for k in keep):
        raise ValueError('保留对象格式不完整')
    for row in reply['动作']:
        effect=row['结果']
        if effect not in EFFECTS:
            raise InstructionError(('请明确' if effect=='需澄清' else '当前无对应动作执行器：')+
                                   (row['未支持要求'] or row['物品'] or '所指操作'))
        item,origin,dest,part=(row[k].strip() for k in ('物品','来源容器','目的地','部位'))
        arm=ARM_NAMES.get(row.get('执行手')) or ARM_NAMES.get(part)
        part=contact_part(item,part)
        count=row['件数']
        if not item or type(count) is not int or count<0 or item in keep:
            raise ValueError('物品、数量或保留条件相互冲突')
        goal=EFFECTS[effect]
        if (goal=='held' and (dest or count!=1)) or (goal!='held' and not dest):
            raise ValueError('最终持有只能取一件且没有放置目的地；放置需指出接收物')
        if origin and origin==dest and len(reply['动作'])==1:raise ValueError('起点和终点被重复填写，仅保留原话明确给出的来源')
        if goal=='inside' and item==dest:
            raise ValueError('被搬物和接收物相同：请从原话分清往哪里放、放什么，保留不同实例的修饰')
        role='scene'
        if steps and steps[-1]['goal']=='inside':
            holder=steps[-1]['destination']
            if item==holder or (item.endswith(holder) and any(s['select'] in item for s in steps if s['destination']==holder)):
                role='receiver_as_pickup'
                if origin==holder:origin=''
            elif origin==holder:role='receiver_as_origin'
            elif dest==holder:role='receiver_as_destination'
        steps.append(dict(**({'arm':arm} if arm else {}),select=item,goal=goal,origin=origin,destination=dest,count=count,
                          part=part,source=role,exclude='、'.join(keep)))
    if not steps:raise ValueError('没有要求执行的动作')
    return steps


def resolve_container_pair(qwen,instruction,row,index):
    """Recover distinct instance descriptions when a draft kept only their common class."""
    item=row['物品']
    question=f'针对下面指令中「{item}」这一步，只摘录来源容器、接收容器两个名词短语，逐字从原话复制，保留另一个、原来、左右及颜色等修饰。不要把容器内部的物品算作来源名称。判断它们是明确不同的实物、明确同一个实物，还是没有说清。不要自行挑左右。原话：'
    if index:question=f'核对第{index+1}个最终动作。'+question
    raw,finish=ask(qwen.endpoint,question+instruction,None,160,obj(来源=TEXT,接收=TEXT,关系=either('不同','同一','不明')))
    if finish!='stop':raise ValueError('来源和接收容器的原文未完整返回')
    evidence=json.loads(raw)
    source,dest=(evidence[k].strip() for k in ('来源','接收'))
    if not source or not dest or source not in instruction or dest not in instruction:
        raise ValueError('未能从指令中核实两个容器的描述')
    if evidence['关系']!='不同':
        raise InstructionError('未指定两个可区分的容器；如要求取出再放回原容器，当前跨容器动作不执行该操作')
    # A model may quote “盒子里的物品” as the source, or include a trailing locative.
    for suffix in ('里面的','里的','内的','中的'):
        if source.endswith(suffix+item):source=source[:-len(suffix+item)];break
    def container_name(text):
        return text.removesuffix('里面').removesuffix('里').removesuffix('内').strip()
    source,dest=container_name(source),container_name(dest)
    if not source or not dest or source==dest:raise ValueError('两个容器缺少可区分的描述')
    row.update(来源容器=source,目的地=dest)


def reconcile_roles(qwen,instruction,steps,rows):
    """Resolve conflicting role columns without asking the model to re-plan any movement."""
    if len(rows)!=len(steps):
        raise ValueError('容器关系表与动作数不同')
    if sum(step['goal']=='inside' for step in steps)<2:
        return rows
    if not any(row['拿起本体']!='-' and step['source']!='receiver_as_pickup' and step['goal']=='inside'
               for step,row in zip(steps,rows)):
        return rows
    options=either('-',*'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    prompt=('只对照原话标注每步的接收容器身份，每步写一个字母，不放入容器的写“-”。'
            '两次进同一实物用相同字母；分开、换一只、不挤一处用不同字母。放回曾经用过的那只，复用那只的字母。'
            '例：勺进一筐，叉进另一个，再把叉放到勺所在的筐 → A,B,A。'
            '用户原话：'+instruction+'。按顺序核对的物品、去向：'+
            json.dumps([(s['select'],s['destination']) for s in steps],ensure_ascii=False))
    raw,finish=ask(qwen.endpoint,prompt,None,90,obj(去向=array(options,len(steps))))
    if finish!='stop':raise ValueError('未核清连续子任务的接收顺序')
    labels=json.loads(raw)['去向']
    if len(labels)!=len(steps) or any((tag=='-')!=(s['goal']!='inside') for tag,s in zip(labels,steps)):
        raise ValueError('子任务的去向与动作不符')
    corrected=[dict(r,放入=tag) for r,tag in zip(rows,labels)]
    for i,(step,row) in enumerate(zip(steps,corrected)):
        if step['source']!='receiver_as_pickup':
            row['拿起本体']='-'
        if not step['origin']:
            row['从中取出']='-'
        else:
            prior=next((k for k in range(i-1,-1,-1) if steps[k]['goal']=='inside' and
                        steps[k]['select']==step['select'] and steps[k]['destination']==step['origin']),None)
            if prior is not None:row['从中取出']=labels[prior]
    return corrected


def bind_symbols(steps, rows):
    """Compile an entity table into references to completed physical effects."""
    if len(rows)!=len(steps):raise ValueError('容器关系表与动作数不同')
    receivers={}
    for index,(step,row) in enumerate(zip(steps,rows),1):
        refs={}
        for role,field in (('item','拿起本体'),('origin','从中取出'),('destination','放入')):
            symbol=row[field]
            if symbol=='-' or (role=='origin' and not step['origin']):continue
            if role=='destination' and step['goal']!='inside':continue
            if symbol in receivers:refs[role]=receivers[symbol]
            elif role=='destination':
                if receivers:
                    previous=list(receivers.values())
                    refs[role]=-previous[-1]
                    if len(previous)>1:step['other_receivers']=previous[:-1]
            # An unbound source is located from its description in the current frame.
            if role=='destination':receivers[symbol]=index
        if 'item' in refs:
            holder_index=refs['item']-1
            holder=steps[holder_index]['destination']
            description=step['select']
            # A numbered container is the thing to pick only when the text plan names the container itself.
            # A relation such as “take the towel from basket A” binds origin, not item.
            identifies_holder=description==holder or (
                description.endswith(holder) and
                any(prior['select'] in description for prior in steps[:index-1]
                    if prior['destination']==holder))
            if step['source']!='receiver_as_pickup' and not identifies_holder:
                refs.pop('item')
        if index>1 and step.get('source')=='receiver_as_pickup' and 'item' not in refs:
            refs['item']=index-1
        if refs.get('destination') and refs['destination'] in (refs.get('item'),refs.get('origin')):
            raise ValueError('同一容器被写成取出又放回，请核对实例表')
        # A source whose explicit name matches a prior receiver is recoverable without another model call.
        if 'origin' not in refs and step['origin']:
            for prior_index in range(index-2,-1,-1):
                prior=steps[prior_index]
                if prior['goal']=='inside' and prior['destination']==step['origin']:
                    refs['origin']=prior.get('refs',{}).get('destination',prior_index+1)
                    if refs['origin']<0:refs['origin']=prior_index+1
                    break
        if refs.get('destination') is not None and refs['destination']==refs.get('origin'):
            raise ValueError('来源与目的地绑定到同一容器')
        if refs:step['refs']=refs


def requested_contact(qwen,instruction,item):
    """Only an explicitly named physical part should bypass automatic contact selection."""
    question=(f'原话要求手夹在「{item}」的哪一个具体部件上？只摘抄原文中的部件名。'
              '把手、上沿、侧边等可以是部件；夹起、夹取、取出、抓住是动作，绝不能作为部件名。'
              '原话没指定部件就输出空字符串，由视觉选择。原话：'+instruction)
    raw,finish=ask(qwen.endpoint,question,None,45,obj(部件=TEXT))
    value=json.loads(raw)['部件'].strip() if finish=='stop' else ''
    return value


def protected_items(qwen,clauses):
    """Read explicit exclusions independently of the proposed pickup list."""
    prompt=('只摘抄用户明确说不能拿走、不能碰、要留在原处的物品名称，逐个列出。没有就填空数组。'
            '「不松手」「不要放下」描述的是拿在手里的状态，没有禁止拿任何物品。'
            '例：「车钥匙别动，笔放进盒」→["车钥匙"]；「别拿遥控器」→["遥控器"]；'
            '「先别松开夹爪」→[]；「让勺子留在盒里，筷子不要搬」→["筷子"]。待核对分句：'+clauses)
    raw,finish=ask(qwen.endpoint,prompt,None,120,obj(保持原位=array(TEXT)))
    if finish!='stop':raise InstructionError('未能读全指令中的保留要求')
    names=json.loads(raw)['保持原位']
    return list(dict.fromkeys(n.strip() for n in names if isinstance(n,str) and n.strip() and n.strip() in clauses))


def interpret(qwen,instruction):
    """Audit semantic meaning, never the spelling of object names or the verb used."""
    qwen.start()
    guide=LANGUAGE_PROMPT+json.dumps(instruction,ensure_ascii=False)
    prompt=guide
    keep=None
    audit_schema=obj(一致={'type':'boolean'},差异=TEXT)
    for attempt in range(2):
        try:
            raw,finish=ask(qwen.endpoint,prompt,None,1600,PLAN_SCHEMA)
            if finish!='stop':raise ValueError('语义清单未完整返回')
            reply=json.loads(raw)
            for index,row in enumerate(reply['动作']):
                if row['结果']=='容器内' and row['来源容器'] and row['来源容器']==row['目的地'] and len(reply['动作'])==1:
                    resolve_container_pair(qwen,instruction,row,index)
            raw_roles=[(row.get('执行手',''),row.get('部位','')) for row in reply['动作']]
            checked_parts=[]
            for row in reply['动作']:
                raw_part=row.get('部位','')
                side=ARM_NAMES.get(row.get('执行手')) or ARM_NAMES.get(raw_part)
                # A direction such as 左手边 describes the item; never use it as an arm instruction.
                if side and not re.search(('左' if side=='left' else '右')+r'(?:手|臂)(?!边|旁|侧|方)',instruction):
                    side=None
                row['执行手']={'left':'左手','right':'右手'}.get(side,'自动')
                part=contact_part(row['物品'],raw_part)
                checked=None
                if part and row['结果'] in EFFECTS:
                    checked=requested_contact(qwen,instruction,row['物品'])
                row['部位']=contact_part(row['物品'],checked) if checked and checked in instruction else ''
                checked_parts.append(checked)
            steps=compile_plan(reply)
            if keep is None:
                clauses=[c for c in re.split(r'[，,。；;！!?？]',instruction) if any(w in c for w in ('不','别','保留','留下','留在原','除了'))]
                keep=protected_items(qwen,'，'.join(clauses)) if clauses else []
            if keep:
                reply['保留']=list(dict.fromkeys([*reply['保留'],*keep]))
                if any(step['select'] in keep for step in steps):
                    raise ValueError('初稿选择了应当留在原位的物品：'+'、'.join(keep))
                for step in steps:step['exclude']='、'.join(reply['保留'])
            surfaces=set()
            for step in steps:
                if step['goal']=='on':surfaces.add(step['destination'])
            for dest in sorted(surfaces):
                question=f'请给描述「{dest}」分类。甲=一整件有水平置物台面的家具或平台，或者垫面、托盘，含用旁边、靠墙、颜色等修饰的整件物品。乙=仅这件家具的局部位置（角、边、特定区域）。丙=不是可直接摆物的水平承托面，如杆、靠背、盖沿。只按这个名词所指的位置判断。'
                raw,finish=ask(qwen.endpoint,question,None,40,obj(类别=either('甲','乙','丙')))
                if finish!='stop':raise ValueError('未确认承托面的放置要求')
                if json.loads(raw)['类别']=='乙':raise InstructionError('当前无对应动作执行器：定点放置到'+dest)
                if json.loads(raw)['类别']=='丙':raise ValueError('重新判断原话对「'+dest+'」要求的关系：放入敞口容器应为容器内；明确要求其它部位不得改为台面放置')
            audit=('核对原话与清单的实际最终结果、对象、数量、先后、排除和指代是否相符。同义改写成立；'
                   '件数0表示全部，不表示零件物品。从左向右逐一数出原话要求到达的位置；同一物体连续两次放置也必须有两项。不能省掉动作，把支撑面变成容器，把指定落点变成任意空位，或把未支持操作改为抓取。'
                   '废物丢进表示放入，取出后没有放置要求表示手持。清理同类垃圾或全部可搬物时件数0；已给具体数量或特指一件时照原话。物体的位置修饰须保留。若原话要求改变姿态而清单未表示，必须填不一致。一致时差异字段填空。核对是否省略了倾倒、旋转或定点放置等真实动作要求。若有实质错误，差异只写一句纠正。原话：'+json.dumps(instruction,ensure_ascii=False)+
                   '。清单：'+json.dumps(reply,ensure_ascii=False))
            schema=audit_schema
            if len(steps)>1 and any(s['goal']=='inside' for s in steps):
                symbol=either('-',*'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                roles=obj(拿起本体=symbol,从中取出=symbol,放入=symbol)
                schema=obj(一致={'type':'boolean'},容器关系=array(roles,len(steps)),差异=TEXT)
                sequence=[(s['select'],r['结果'],s['count'],s['exclude']) for s,r in zip(steps,reply['动作'])]
                audit=(
                    '从用户原话独立还原容器身份。给每一只实际容器起代号A、B、C。每个子任务按顺序填一行。'
                    '拿容器本体才填拿起本体；从中取出填动作发生前物品所在的容器；放入填接收容器。没有则填“-”。'
                    '说各放一个、分开放、换一只，必须是不同代号。一起放、同一个、也放刚才那个，用已有代号。'
                    '物品未说明来源就填“-”。先装再提该容器，第二步拿起本体沿用第一步放入代号。'
                    '例：勺子进碗、叉子也去刚才那个 → [-,-,A],[-,-,A]。两件分开放两个筐，再把第二件移到第一筐 → [-,-,A],[-,-,B],[-,B,A]。'
                    '最后核对动作表是否完整保留物品、时间顺序、排除、数量、夹取或放置要求。表格未列容器字段，由你还原，不能因表格不含容器而判不一致。'
                    '全部一致时填一致=true，差异填空。原话：'+json.dumps(instruction,ensure_ascii=False)+
                    '。动作表（物品、结果、件数、排除）：'+json.dumps(sequence,ensure_ascii=False))
            raw,finish=ask(qwen.endpoint,audit,None,550,schema)
            if finish!='stop':raise ValueError('语义核对未完整返回')
            review=json.loads(raw)
            if review['一致'] is not True:raise ValueError(review['差异'] or '结果与原意不符')
            if '容器关系' in schema['properties']:
                bind_symbols(steps,reconcile_roles(qwen,instruction,steps,review['容器关系']))
            from .inspection import active
            ctx=active.get()
            if ctx is not None:
                ctx.event('handoff',title='抓法字段对照',detail={'子任务':[
                    dict(物品=step['select'],初稿执行手=raw_arm,初稿部位=raw_part,复核部位=checked,
                         执行手=row['执行手'],采用部位=step['part'])
                    for step,row,(raw_arm,raw_part),checked in zip(steps,reply['动作'],raw_roles,checked_parts)]})
            return steps
        except InstructionError:
            raise
        except (ValueError,KeyError,TypeError) as error:
            if attempt:raise InstructionError('指令拆解未完成：'+str(error)) from error
            rewrite,stop=ask(qwen.endpoint,'将原话等义改写成明确的祈使句，表达期望的最终物理状态。如“我想书在包里”改为“把书放进包里”。“往袋中再添一支笔”改为“另外拿一支笔放入袋子”。不要添加或省略物品、位置、次序和约束。只输出改写句。原话：'+instruction,None,180)
            prompt=guide+'。上一版的问题：'+str(error)
            if stop=='stop' and rewrite.strip():prompt+='。辅助改写（以原话为准）：'+rewrite.strip()


