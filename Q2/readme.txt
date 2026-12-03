To generate the results for Q2.2, compile the program:
`nvcc A2_Q2_kernel cu -o kernel`
and run it with the configuration:
`./kernel 1024 1024 1024`

To generate the results for Q2.3, just run the compiled program with a needed configuration:
`./kernel 513 8192 1023`

To generate the results for  Q2.4, run the program using ncu, the Nsight Compute Tool:
`ncu --section LaunchStats --section Occupancy -o q2_1024 ./kernel 1024 1024 1024 1`
`ncu --section LaunchStats --section Occupancy -o q2_513 ./kernel 513 8192 1023 1`
Use "1" to run the program in "profiling mode". It skips the kernel warmups, which are unnecessary for the ncu profiling.


To generate the results for Q2.5, run the submitted script Q2_5_eval_script.sh
It iterates over a loop of different matrix sizes as inputs.
The plot (and some other plots, not used in the final report) are generated using the submitted python script.