cd /home/user/ocr/data/raw/more; B=https://huggingface.co/datasets
g(){ [ -s $1 ] || curl -sSL --retry 6 --retry-delay 8 -o $1 "$2"; }
for s in train train_batch2 validation test test_2015; do g bentham_$s.parquet "$B/dronefreak/Bentham-HTR/resolve/refs%2Fconvert%2Fparquet/full/$s/0000.parquet"; done & for s in train test; do g sroie_$s.parquet "$B/jsdnrs/ICDAR2019-SROIE/resolve/refs%2Fconvert%2Fparquet/default/$s/0000.parquet"; done & wait; ls -la
