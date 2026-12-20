"""SAM3 text prompts and labels shared by the upload API and video worker."""

BUMP = "speed bump"
BUMP_PROMPT = "striped speed bump on the road"
ALIASES = {
    "车辆": "car",
    "汽车": "car",
    "小汽车": "car",
    "减速带": BUMP,
    "speed bumps": BUMP,
    "speedbump": BUMP,
    BUMP_PROMPT: BUMP,
}


def concepts(query):
    labels = []
    for term in query.replace("，", ",").split(","):
        label = " ".join(term.lower().split())
        label = ALIASES.get(label, label)
        if not label:
            raise ValueError("请在逗号两侧都填写跟踪目标。")
        if label not in labels:
            labels.append(label)
    if len(labels) > 2:
        raise ValueError("纯 SAM3 每次支持一到两个类别，如 car, speed bump。")
    return labels


def prompt(label):
    return BUMP_PROMPT if label == BUMP else label
