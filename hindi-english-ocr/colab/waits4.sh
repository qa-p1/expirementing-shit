# wait for the small model's third test
bash colab/waiteval.sh s4 3; timeout 100 colab --auth adc download -s big /content/s4/ema.pt runs/s4/mid3.pt >/dev/null 2>&1; bash src/tryckpt.sh runs/s4/mid3.pt s4mid3 PP-OCRv6_small_rec_st
