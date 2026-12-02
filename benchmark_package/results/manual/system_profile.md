# Hardware and experiment configuration

| Item | Recorded value |
|---|---|
| # System and benchmark configuration |  |
| Hostname | dev-server |
| Virtualization | vmware |
| Guest OS | Ubuntu 26.04 LTS |
| Kernel | 7.0.0-38-generic |
| Architecture | x86_64 |
| CPU model visible inside guest | 13th Gen Intel(R) Core(TM) i5-13420H |
| Guest-visible sockets | 8 |
| Guest-visible physical cores | None |
| Guest-visible logical CPUs | 8 |
| CPUs allowed by process affinity | 8 |
| CPU governor | None |
| Guest RAM total | 3.27 GiB |
| Guest RAM available at capture | 2.26 GiB |
| Windows host physical CPU (user supplied) | Not supplied |
| VM vCPU allocation (user supplied) | 2 |
| VM RAM allocation (user supplied) | Not supplied |
| Compiler | g++ |
| Compiler version | g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
Copyright (C) 2025 Free Software Foundation, Inc.
This is free software; see the source for copying conditions.  There is NO
warranty; not even for MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. |
| Compiler flags | -std=c++11 -O3 -fopenmp -Wall |
| Build command | g++ pWord2Vec.cpp -o pWord2Vec_manual -std=c++11 -O3 -fopenmp -Wall |
| Binary SHA-256 | 2b0bcd3183f852fc7354be8d0b538263feb930cc7884e5a6765777b320054562 |
| Dataset | /root/paralell-computing/pWord2Vec/data/text8 |
| Dataset size | 95.37 MiB |
| Threads | 1, 2 |
| Warmups per thread count | 1 |
| Measured repeats | 3 |
| Iterations | 5 |
| Vector size | 300 |
| Window | 5 |
| Negative samples | 5 |
| Batch size | 11 |
| Disk streaming | False |
