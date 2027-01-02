"""用标准库生成两张可缩放的中文流程图。"""
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parent
INK = '#172d43'
GRAY = '#44586c'
EDGE = '#627990'
THEMES = {
    'navy':('#18344e','#18344e','#ffffff','#dfebf6'),
    'blue':('#ebf3ff','#789fd4','#19549a','#264a73'),
    'green':('#e6f6f2','#4ba797','#096959','#22594f'),
    'orange':('#fff4e4','#da9e4b','#924b07','#73461a'),
    'white':('#ffffff','#b9cbdc',INK,GRAY),
}
svg = []


def rect(x,y,w,h,c,stroke,r=14):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{stroke}" stroke-width="1.7"/>')


def label(x,y,s,size=20,c=INK,bold=False,anchor='middle'):
    weight = 700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-weight="{weight}" font-size="{size}">{escape(s)}</text>')


def box(x,y,w,h,title,lines=(),theme='white'):
    bg,edge,title_color,body = THEMES[theme]
    rect(x,y,w,h,bg,edge)
    x0 = x+w/2
    y0 = y+h/2-len(lines)*15+7
    label(x0,y0,title,23,title_color,True)
    for j,line in enumerate(lines,1):
        label(x0,y0+30*j,line,19,body)


def arrow(path,c=EDGE):
    marker = 'arrow' if c==EDGE else 'amber'
    svg.append(f'<path d="{path}" stroke="{c}" stroke-width="2.6" stroke-linejoin="round" fill="none" marker-end="url(#{marker})"/>')


def start(title,desc,height):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" width="1120" height="{height}" role="img" font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif"><title>{escape(title)}</title><desc>{escape(desc)}</desc>')
    for name,color in [('arrow',EDGE),('amber','#b7751e')]:
        svg.append(f'<defs><marker id="{name}" markerWidth="9" markerHeight="9" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="{color}"/></marker></defs>')
    rect(1,1,1118,height-2,'#f7fafd','#e2ebf3',16)
    label(42,56,title,32,INK,True,'start')
    label(43,94,desc,20,GRAY,False,'start')


def finish(name):
    (ROOT/(name+'.svg')).write_text('\n'.join(svg+['</svg>\n']),encoding='utf-8')


def model():
    start('触觉位移模型   /   冻结全局编码器，训练局部 CNN 与融合头',
          '蓝色为冻结权重，绿色为本次训练参数。B 表示帧对数，N 表示批内所有有效黑点数。',1054)
    box(42,122,1036,90,'六通道差分图  [B, 6, 320, 240]    ＋    背景黑点起点  [N, 2]',
        ['按帧编号关联每个黑点与对应图像。训练标签只用于计算损失。'],'navy')
    arrow('M288 212 V254')
    arrow('M813 212 V254')
    box(42,256,492,133,'C 组 Teacher   ·   冻结',
        ['ViT-B/16，12 个 Transformer 块','20 × 15 个图块，每个图块 768 维'],'blue')
    box(558,256,520,133,'以背景起点裁剪局部窗口',
        ['每个黑点取 32 × 32 × 6 的窗口','附加中心先验和半径，共 8 通道'])
    arrow('M288 389 V424')
    arrow('M813 389 V424')
    box(42,426,492,122,'提取起点对应的全局与局部信息',
        ['图块均值 768 维，按帧广播到每个点','所在图块、插值特征及位置共 1,540 维'])
    box(558,426,520,122,'局部 CNN   ·   52,963 个可训练参数',
        ['预测 16 × 16 热图和每格的二维偏移','加权得到局部位移 d  [N, 2]'],'green')
    arrow('M288 548 V586')
    arrow('M792 548 V586')
    box(42,588,492,98,'场景与起点投影',
        ['768 → 64 维　　1,540 → 128 维'],'green')
    box(558,588,423,98,'局部投影',
        ['热图概率与 d / 16 拼接，258 → 64 维'],'green')
    arrow('M288 686 V723')
    arrow('M765 686 V723')
    box(42,725,939,100,'融合头   ·   三路投影及读出共 292,522 个可训练参数',
        ['拼接为 256 维，经 96 维隐藏层预测二维残差 Δd'],'green')
    arrow('M510 825 V863')
    arrow('M1030 548 V910 H984','#b7751e')
    label(1053,710,'d',25,'#924b07',True)
    box(42,865,939,91,'逐点预测位移   d + Δd   [N, 2]',
        ['在预处理图像上，向右为 x 正方向，向下为 y 正方向，单位为 px。'],'navy')
    label(43,1010,'训练损失  =  融合位移损失  +  0.5 × 局部位移损失  +  0.15 × 热图交叉熵',21,INK,True,'start')
    finish('tacverse_model')


def flow():
    start('TacVerse 数据流   /   固定 10% 训练样本，迭代 10 轮',
          '训练、验证和测试按原有划分隔离。下图中的数量均为帧对数，另有说明的除外。',1130)
    box(42,120,1036,86,'168 个任务   ·   历史索引共 501,944 对',
        ['训练 401,759　　　验证 50,221　　　测试 49,964'],'navy')
    arrow('M387 206 V246')
    arrow('M908 206 V246')
    box(42,248,684,105,'训练集按任务分层，无放回抽样',
        ['固定 40,176 对，来自 16,657 条采集序列'],'blue')
    box(756,248,322,105,'保留验证与测试分区',
        ['仅读取既有评估子集'],'orange')
    arrow('M211 353 V394')
    arrow('M556 353 V394')
    box(42,396,330,161,'输入图像',
        ['t、t−3 分别减背景','偏移、截断、预处理','拼成 6 × 320 × 240'])
    box(396,396,330,161,'黑点起点与位移参考',
        ['背景 → t−3 → t 跟踪','保留匹配成功且','邻域残差 ≤ 6 px 的点'])
    arrow('M211 557 V596')
    arrow('M556 557 V596')
    box(42,598,684,99,'按帧对编号对齐像素、起点和参考位移',
        ['逐轮打乱，整帧与起点、位移向量同步翻转'])
    arrow('M384 697 V734')
    box(42,736,684,108,'更新 CNN 与融合头，冻结 C 组 ViT',
        ['每轮 1,256 步，共 12,560 步，逐轮保存权重'],'green')
    arrow('M917 353 V735')
    arrow('M726 790 H754')
    box(756,737,322,105,'验证子集  ·  448 对',
        ['每轮计算验证分数'],'orange')
    arrow('M384 844 V883')
    arrow('M817 842 V930 H730','#b7751e')
    box(42,885,684,93,'锁定验证最优轮与第 10 轮',
        ['测试结果不参与选模'],'green')
    arrow('M1078 298 H1095 V1007 H993 V1022')
    box(756,1024,322,86,'两组测试子集',
        ['留出 384 对，强变化 256 对'],'orange')
    arrow('M384 978 V1022')
    arrow('M756 1067 H730','#b7751e')
    box(42,1024,684,86,'与旧 CNN 逐点比较，按序列配对重抽 5,000 次',
        ['大位移 EPE、运动点 EPE、虚动率及极端位移误差'],'navy')
    finish('tacverse_flow')


if __name__=='__main__':
    model()
    flow()
