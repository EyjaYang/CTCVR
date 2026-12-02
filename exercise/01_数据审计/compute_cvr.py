import json
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'reports/audit_smoke/audit.json'

with open(path, 'r') as f:
    data = json.load(f)
train_click_num = (data['splits']['train']['sample']['label_counts']['1,0']
                   + data['splits']['train']['sample']['label_counts']['1,1'])
train_click_conversion_num = data['splits']['train']['sample']['label_counts']['1,1']
test_click_num = (data['splits']['test']['sample']['label_counts']['1,0']
                  + data['splits']['test']['sample']['label_counts']['1,1'])
test_click_conversion_num = data['splits']['test']['sample']['label_counts']['1,1']
train_cvr = train_click_conversion_num / train_click_num
test_cvr = test_click_conversion_num / test_click_num
print(f'train_cvr: {train_cvr:.6%}, test_cvr: {test_cvr:.6%}')
