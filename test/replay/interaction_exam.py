"""Exercise the semantic planner through a local model without connecting to a robot driver.

Run with --generate to write a new question set. Reuse that file to compare versions.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from autolife_atlas_operations.interaction.task_semantics import InstructionError, interpret
from autolife_atlas_operations.qwen_rules import ask


CASES = {
    'different': '先放{a}再放{b}，分别放进两只不同的筐，不指定左右',
    'same': '把{a}放进一个容器，随后把{b}也放到刚才那个容器里',
    'exchange': '把{a}、{b}依次分装两筐，再把第二件从它的筐移到第一件所在的筐',
    'holder': '将{b}收进筐，再拿起装着它的筐本身拿在手里',
    'surface': '从篮子里取出{b}放在桌面上',
    'keep': '把可收纳的小物件全部收到盒里，唯独不要动房卡',
    'unsupported': '把柜门打开，不要搬走柜子',
}


def matches(row, plan):
    kind=row['case']
    effects=[step['goal'] for step in plan]
    refs=[step.get('refs',{}) for step in plan]
    if kind in ('different','same','exchange'):
        length=3 if kind=='exchange' else 2
        order=[row['a'],row['b']]+([row['b']] if length==3 else [])
        correct=effects==['inside']*length and all(n in s['select'] for n,s in zip(order,plan))
        return (correct and refs[1].get('destination')==(1 if kind=='same' else -1) and
                (length==2 or (refs[2].get('origin')==2 and refs[2].get('destination') in (1,-2))))
    if kind=='holder':
        return effects==['inside','held'] and row['b'] in plan[0]['select'] and refs[1].get('item')==1
    if kind=='surface':
        return effects==['on'] and row['b'] in plan[0]['select'] and bool(plan[0]['origin'])
    return kind=='keep' and effects==['inside'] and plan[0]['count']==0 and '房卡' in plan[0]['exclude']


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('questions',type=Path)
    cli.add_argument('--endpoint',required=True)
    cli.add_argument('--generate',action='store_true')
    cli.add_argument('--items',nargs=2,default=['水杯','毛巾'])
    args=cli.parse_args()
    if urlsplit(args.endpoint).hostname not in ('localhost','127.0.0.1','::1'):
        cli.error('仅支持本机视觉服务')
    q=SimpleNamespace(endpoint=args.endpoint,start=lambda:None)
    if args.generate:
        rows=[]
        for kind,template in CASES.items():
            a,b=args.items
            prompt=('你是出题人。将目标改写成一条自然中文口令，保留物品原名及所有先后、排除和同异关系。'
                    '可改语序、指代、说法。只输出一道题，不要答案。目标：'+template.format(a=a,b=b))
            raw,finish=ask(q.endpoint,prompt,None,160)
            if finish!='stop' or not raw.strip():raise ValueError('出题未完成：'+kind)
            rows.append(dict(case=kind,a=a,b=b,text=raw.strip()))
        with args.questions.open('x',encoding='utf8') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        return
    passed=0
    rows=[json.loads(line) for line in args.questions.read_text('utf8').splitlines() if line.strip()]
    for row in rows:
        try:
            plan=interpret(q,row['text']);ok=matches(row,plan);details=plan
        except InstructionError as exc:
            ok=row['case']=='unsupported' and '无对应动作执行器' in str(exc);details=str(exc)
        print(json.dumps(dict(**row,ok=ok,result=details),ensure_ascii=False),flush=True)
        passed+=ok
    print(f'{passed}/{len(rows)}')
    if not rows or passed!=len(rows):raise SystemExit(1)


if __name__=='__main__':main()
