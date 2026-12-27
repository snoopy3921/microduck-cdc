"""Hiểu lệnh offline (dự phòng khi không gọi được Claude): khớp từ khoá tiếng Việt, không cần mạng, không tốn tiền.

Chỉ hiểu từ, không hiểu câu: nói gọn kiểu "lộn một vòng", "đá chân trái", "ngồi xuống rồi kêu một tiếng".
- Tách câu theo "rồi / xong / sau đó / tiếp theo / và / thêm / dấu phẩy", làm theo thứ tự.
- Phần có "đừng / khỏi / không cần / chưa cần", hoặc nghe như kể chuyện (đang, đã, hôm qua, chờ, ăn…) thì bỏ qua.
- Trong một phần, mỗi từ khoá chỉ thuộc về một kỹ năng; ưu tiên cụm dài ("đứng yên" là dừng lại, không phải đứng dậy).
- Không khớp gì thì không làm, không đoán bừa. Đi / chạy / quay: vịt chưa đi theo giọng nói.
So trên chữ có dấu (Zipformer ra chữ có dấu); "dừng" và "đứng" mà bỏ dấu thì trùng nhau.
"""
import re
import unicodedata

# (kỹ năng, regex). Thứ tự = ưu tiên khi hai từ khoá đè lên nhau.
RULES = [
    ('da_chan_trai', r'(?:đá|sút|đạp)\b[^,]*?\btrái\b|\btrái\b[^,]*?\b(?:đá|sút|đạp)'),
    ('da_chan_phai', r'(?:đá|sút|đạp)\b[^,]*?\bphải\b|\bphải\b[^,]*?\b(?:đá|sút|đạp)'),
    ('dung_lai', r'\b(?:dừng|ngừng|ngưng|đứng yên|đứng im|đứng lại|stop|thôi đi)\b'),
    ('dung_day', r'\b(?:đứng (?:dậy|lên|giậy|dạy|thẳng)|dậy|giậy|dạy đi|đứng)\b'),
    ('ngoi_xuong', r'\bngồi\b'),
    ('lon_vong', r'\b(?:lộn|nhào|lăn|lộn vồng|lộn vòng)\b'),
    ('cui_nhat_do', r'\b(?:nhặt|lượm|cúi|mổ|gắp)\b'),
    ('gat_dau', r'\bgật\b'),
    ('lac_dau', r'\blắc\b'),
    ('nghieng_dau', r'\b(?:nghiêng|ngoẹo|nghẹo)\b'),
    ('chao', r'\b(?:chào|hello|hi)\b'),
    ('keu', r'\b(?:kêu|hét|la lên|quác|cạc|gáy)\b'),
]
WALK = r'\b(?:đi tới|đi lui|đi thẳng|đi tiếp|đi về|tiến|lùi|chạy|quay|rẽ|bước)\b'
SPLIT = r'\s*(?:,|;|\.|\brồi\b|\bxong\b|\bsau đó\b|\btiếp theo\b|\btiếp đó\b|\bvà\b|\bthêm\b|\bxong rồi\b)\s*'
NEGATIVE = r'\b(?:đừng|khỏi|không cần|chưa cần|không được|cấm)\b'
# kể chuyện, không phải ra lệnh: "hôm qua tao đứng chờ mày", "tao đang ngồi ăn cơm"
NARRATIVE = r'\b(?:đang|đã|hôm qua|hôm nay|hồi nãy|lúc nãy|tối qua|sáng nay|chờ|đợi|ăn|uống|ngủ)\b'
MAX_ACTIONS = 4
COMPILED = [(skill, re.compile(rx)) for skill, rx in RULES]


def _norm(text):
    return ' '.join(unicodedata.normalize('NFC', text).lower().split())


def understand(text):
    """-> {'actions': [kỹ năng...], 'reply': str | None}"""
    actions, skipped, walk = [], [], False
    for clause in re.split(SPLIT, _norm(text)):
        if not clause:
            continue
        if re.search(NEGATIVE, clause):
            skipped.append(clause)
            continue
        if re.search(NARRATIVE, clause):
            continue
        if re.search(WALK, clause):
            walk = True
        spans = []
        for skill, rx in COMPILED:
            for m in rx.finditer(clause):
                if all(m.end() <= a or m.start() >= b for a, b, _ in spans):
                    spans.append((m.start(), m.end(), skill))
        for _, _, skill in sorted(spans):
            if not actions or actions[-1] != skill:
                actions.append(skill)
    actions = actions[:MAX_ACTIONS]
    if actions:
        return {'actions': actions, 'reply': None}
    if walk:
        return {'actions': [], 'reply': 'Vịt chưa biết đi theo giọng nói.'}
    if skipped:
        return {'actions': [], 'reply': 'Ok, không làm.'}
    return {'actions': [], 'reply': 'Không hiểu lệnh (đang hiểu offline, nói gọn hơn nhé).'}
