for s in 64 128 256 384 512 768 1024 1536 2048; do
    ./kernel $s $s $s | grep ^CSV >> results_Q2_5.csv
done