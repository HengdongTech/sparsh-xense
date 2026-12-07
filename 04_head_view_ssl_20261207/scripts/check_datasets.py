from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from huggingface_hub import HfApi


root = Path('/home/holdon/Projects/TacVerse-xtac-umi-g1-head-view')
rows = [line.split('\t') for line in (root / 'revisions.tsv').read_text().splitlines() if line.strip()]


def check(row):
    repo, revision, name = row
    try:
        info = HfApi().dataset_info(repo, revision=revision, files_metadata=True, timeout=20)
        total = matched = missing = mismatched = unknown = 0
        for entry in info.siblings:
            path = root / name / entry.rfilename
            if entry.size is None:
                unknown += 1
                continue
            total += entry.size
            if not path.is_file():
                missing += 1
            elif path.stat().st_size != entry.size:
                mismatched += 1
            else:
                matched += entry.size
        return {'dataset': name, 'files': len(info.siblings), 'total_bytes': total,
                'matched_bytes': matched, 'missing': missing, 'mismatched': mismatched,
                'unknown': unknown, 'complete_by_size': missing == mismatched == unknown == 0}
    except Exception as error:
        return {'dataset': name, 'error': type(error).__name__}


# 边完成边输出，便于在不稳定的远程连接上保留已核对的结果。
results = []
with ThreadPoolExecutor(max_workers=3) as pool:
    for future in as_completed([pool.submit(check, row) for row in rows]):
        result = future.result()
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
print(json.dumps({'complete_by_size': sum(r.get('complete_by_size', False) for r in results),
                  'datasets': len(rows)}, ensure_ascii=False), flush=True)
