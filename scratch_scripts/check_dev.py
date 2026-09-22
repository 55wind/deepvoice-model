import sys, zipfile
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
z = zipfile.ZipFile(r'E:\dacon236749_data\raw\ctrsvdd\dev_set.zip')
print('항목', len(z.namelist()))
print('CRC 손상:', z.testzip() or '없음')
