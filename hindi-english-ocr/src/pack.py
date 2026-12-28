"""ready-to-use folders and zips. usage: pack.py NAME READER_ONNX [NAME READER_ONNX ..]"""
import sys,os,shutil,re
D=dict(fast='Mini Pini Fast: for the slowest phones and computers.',standard='Mini Pini: the everyday version.',max='Mini Pini Max: the same reader without shrinking to 8 bits.')
for n,o in zip(sys.argv[1::2],sys.argv[2::2]):
    d='dist/mini-pini'+('' if n=='standard' else '-'+n);os.makedirs(d,exist_ok=True)
    for a,b in((o,'reader.onnx'),(re.sub(r'(_int8|_fp16)?\.onnx$','',o)+'.chars.txt','reader.chars.txt'),('models/PP-OCRv6_tiny_det/inference.onnx','lines.onnx'),('exp/words.bin','words.bin'),('src/minipini.py','minipini.py'),('src/ocr.py','ocr.py'),('src/lexdec.py','lexdec.py')): shutil.copy(a,f'{d}/{b}')
    open(d+'/requirements.txt','w').write('numpy\nopencv-python-headless\nonnxruntime\n')
    open(d+'/README.md','w',encoding='utf8').write(f'''# {D[n]}
Reads Hindi and English, printed or handwritten, from a photo. Runs on the device, without internet.

    pip install -r requirements.txt
    python minipini.py photo.jpg                 (headings, tables, lists as Markdown)
    python minipini.py bill.jpg --out xlsx       (tables as an Excel file)
    python minipini.py page.jpg --out pdf        (the photo with searchable text)

Other outputs: txt, json (all details, including bill fields and unsure words), csv.
From Python: `from minipini import MiniPini, to_text; print(to_text(MiniPini("reader.onnx", "lines.onnx", "words.bin").scan("photo.jpg")))`

Trained partly on data sets that allow only non-commercial or research use, so please do not sell it.
Built on PP-OCRv6 (Apache 2.0). Details and test results: hindi-english-ocr/README.md in the project repository.
''')
    shutil.make_archive(d,'zip','dist',os.path.basename(d));print(d,f'{sum(os.path.getsize(d+"/"+f) for f in os.listdir(d))/1e6:.1f} MB unpacked, zip {os.path.getsize(d+".zip")/1e6:.1f} MB')
