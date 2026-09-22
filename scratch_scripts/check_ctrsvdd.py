import sys, zipfile
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
z = zipfile.ZipFile(r"D:\ORCA\Deepvoice_Model\data\external\raw\ctrsvdd\train_set.zip")
ns = z.namelist()
print(f"항목 {len(ns):,}개")
import collections
print("확장자:", dict(collections.Counter(
    n.rsplit('.',1)[-1].lower() if '.' in n else '(폴더)' for n in ns).most_common(4)))
print("예시:", ns[:3])
bad = z.testzip()
print("CRC 손상:", bad if bad else "없음")
