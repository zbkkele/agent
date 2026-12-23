import json
from functools import lru_cache
from pathlib import Path
from typing import Any

# 常见问题初始化数据
FAQ_LIST: list[dict[str, Any]] = [
    {
        "id": 1,
        "question": "本学期什么时候选课？",
        "answer": "2026-2026学年第二学期选课安排：2026年2月24日（星期一）至2026年3月6日（星期五），共3天。第一轮选课大一大四大四年级、第二轮选课大二大三。请登录教务系统，在“选课”菜单按时间安排操作。",
        "keywords": "选课,选课时间,选课安排",
        "category": "学业咨询",
        "priority": "HIGH",
        "enabled": True,
    },
    {
        "id": 2,
        "question": "挂科了怎么办？",
        "answer": "挂科科目需在下一次选课期间重修，重修成绩于重修结束后的下一学期开学初发放。若重修仍不及格，可按学校规定申请补考或重修，请以教务处最新通知为准。",
        "keywords": "挂科,重修,补考",
        "category": "学业咨询",
        "priority": "HIGH",
        "enabled": True,
    },
    {
        "id": 3,
        "question": "GPA怎么计算？",
        "answer": "GPA = Σ(课程学分 × 课程成绩绩点) / Σ课程学分。成绩与绩点对应关系为：90-100→4.0，85-89→3.7，82-84→3.3，78-81→3.0，75-77→2.7，72-74→2.3，68-71→2.0，64-67→1.5，60-63→1.0，60以下为0。",
        "keywords": "GPA,绩点,平均分",
        "category": "学业咨询",
        "priority": "HIGH",
        "enabled": True,
    },
    {
        "id": 4,
        "question": "校园卡丢失怎么办？",
        "answer": "校园卡丢失后请立即在校园卡中心或自助终端挂失，补办需携带本人身份证及学生证，卡费5元，新卡需当日激活。挂失前产生的消费需本人到窗口核实处理。",
        "keywords": "校园卡,挂失,补办",
        "category": "校园服务",
        "priority": "HIGH",
        "enabled": True,
    },
    {
        "id": 5,
        "question": "如何申请成绩复核？",
        "answer": "成绩复核在每学期开学后2周内申请，登录教务系统“成绩查询—成绩复核”提交申请，填写复核课程与理由，教务处将在7个工作日内公布复核结果。",
        "keywords": "成绩复核,复核",
        "category": "学业咨询",
        "priority": "MEDIUM",
        "enabled": True,
    },
    {
        "id": 6,
        "question": "奖学金评定标准是什么？",
        "answer": "奖学金评定以综测成绩为依据，综合素质测评由思想品德、学业成绩、社会实践三部分构成。学业成绩占比不低于60%。具体名额与分数线以学生工作处通知为准。",
        "keywords": "奖学金,评定,综测",
        "category": "奖助学金",
        "priority": "HIGH",
        "enabled": True,
    },
    {
        "id": 7,
        "question": "毕业论文答辩流程是什么？",
        "answer": "毕业论文流程：开题（3月）→ 中期检查（4月）→ 查重（5月）→ 预答辩（5月下旬）→ 正式答辩（6月）→ 成绩汇总归档（6月底）。请关注学院通知的时间节点。",
        "keywords": "毕业论文,答辩,开题",
        "category": "学业咨询",
        "priority": "MEDIUM",
        "enabled": True,
    },
    {
        "id": 8,
        "question": "四六级报名时间是什么时候？",
        "answer": "大学英语四六级考试每年6月、12月各举行一次，报名一般在考前2个月开放，通过教务系统统一报名。请关注教务处发布的报名通知。",
        "keywords": "四六级,英语,报名",
        "category": "学业咨询",
        "priority": "MEDIUM",
        "enabled": True,
    },
    {
        "id": 9,
        "question": "图书馆开放时间？",
        "answer": "图书馆周一至周日 8:00-22:00 开放，自习区延长至 23:00（考试周除外）。借阅每次最多10册，借期30天，可续借1次。",
        "keywords": "图书馆,开放时间,借阅",
        "category": "校园服务",
        "priority": "LOW",
        "enabled": True,
    },
    {
        "id": 10,
        "question": "校园卡充值及费用明细？",
        "answer": "校园卡可在自助终端、微信公众号“校园卡服务”或财务处窗口充值，充值后可在“我的账单”查询消费明细。丢失交易记录可在3个工作日内提交核查申请。",
        "keywords": "校园卡,充值,账单",
        "category": "校园服务",
        "priority": "LOW",
        "enabled": True,
    },
    {
        "id": 11,
        "question": "宿舍报修流程是什么？",
        "answer": "宿舍报修可通过“后勤服务”微信公众号或校园网后勤系统提交，填写房间号与故障描述；紧急漏水断电请拨打后勤值班电话。维修一般在24小时内完成。",
        "keywords": "报修,宿舍,维修",
        "category": "设施报修",
        "priority": "MEDIUM",
        "enabled": True,
    },
]



# 选课安排
COURSE_SCHEDULE: list[dict[str, Any]] = [
    {
        "name": "第一轮选课（大一大四）",
        "start": "2026-02-24",
        "end": "2026-02-25",
        "description": "大一、大四年级按学院教学计划开放选课，开放2天",
    },
    {
        "name": "第二轮选课（大二大三）",
        "start": "2026-02-26",
        "end": "2026-02-27",
        "description": "第一轮选课结束后开放，开放2天",
    },
    {
        "name": "补选与退课",
        "start": "2026-03-02",
        "end": "2026-03-06",
        "description": "补选、退课集中在教务系统“选课”菜单办理",
    },
    {
        "name": "重修选课",
        "start": "2026-03-02",
        "end": "2026-03-06",
        "description": "挂科科目需在本次选课期间完成重修选课",
    },
]

# 考试安排（本地演示数据）
EXAM_SCHEDULE: list[dict[str, Any]] = [
    {
        "name": "期末考试周",
        "start": "2026-06-22",
        "end": "2026-07-03",
        "description": "各课程按学院教学安排考试，共12天",
    },
    {
        "name": "补考安排",
        "start": "2026-06-25",
        "end": "2026-08-30",
        "description": "补考与重修成绩发放时间，具体科目以教务处通知为准",
    },
    {
        "name": "英语四、六级",
        "start": "2026-06-13",
        "end": "2026-06-13",
        "description": "每年6月、12月各举行一次，报名一般在考前2个月开放",
    },
]

POLICIES: list[dict[str, Any]] = [
    {
        "name": "本科生休学与复学管理办法",
        "start": "",
        "end": "",
        "description": "休学申请每学期开学前办理，需学院审核并报教务处备案；复学需在开学后2周内提交申请并完成课程衔接审核。",
        "category": "学籍管理",
    },
    {
        "name": "本科生转专业实施细则",
        "start": "",
        "end": "",
        "description": "转专业在大一下学期末开放申请，需满足平均学分绩点要求，经学院审核、教务处审批后生效。",
        "category": "学籍管理",
    },
    {
        "name": "学生宿舍报修与退宿管理办法",
        "start": "",
        "end": "",
        "description": "报修通过“后勤服务”微信公众号或校园网后勤系统提交，紧急漏水断电拨打后勤值班电话，一般维修24小时内完成。",
        "category": "校园服务",
    },
    {
        "name": "国家奖学金评定办法",
        "start": "",
        "end": "",
        "description": "以综合测评为依据，思想品德、学业成绩、社会实践三部分构成，学业成绩占比不低于60%，名额与分数线以学生工作处通知为准。",
        "category": "奖助学金",
    },
    {
        "name": "学院实验室安全守则",
        "start": "",
        "end": "",
        "description": "进入实验室须完成安全培训并佩戴防护用品；实验操作须两人以上在场，违规操作按学院规定处理。",
        "category": "教学管理",
    },
    {
        "name": "教师教学工作量和课程认定办法",
        "start": "",
        "end": "",
        "description": "教师每学期承担课程需在教务系统完成课程认定，工作量核算与年度考核、职称评审挂钩。",
        "category": "教学管理",
    },
]

DEFAULT_TERM = "2025-2026-2"

CALENDAR_FILE = Path(__file__).resolve().parents[2] / "data" / "campus_calendar.json"


@lru_cache(maxsize=1)
def load_calendar() -> dict[str, Any]:
    return json.loads(CALENDAR_FILE.read_text(encoding="utf-8"))
