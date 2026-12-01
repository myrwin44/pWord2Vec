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
| Guest-visible sockets | 2 |
| Guest-visible physical cores | None |
| Guest-visible logical CPUs | 2 |
| CPUs allowed by process affinity | 2 |
| CPU governor | None |
| Guest RAM total | 3.27 GiB |
| Guest RAM available at capture | 2.67 GiB |
| Windows host physical CPU (user supplied) | Intel Core i5-xxxx |
| VM vCPU allocation (user supplied) | 4 |
| VM RAM allocation (user supplied) | 8.0 GiB |
| Compiler | icpx |
| Compiler version | None |
| Compiler flags | -O3 -qopenmp -qmkl=sequential |
| Build command | make pWord2Vec |
| Binary SHA-256 | 2b0bcd3183f852fc7354be8d0b538263feb930cc7884e5a6765777b320054562 |
| Dataset | /root/paralell-computing/pWord2Vec/data/text8 |
| Dataset size | 134.00 B |
| Threads | 1, 2, 4, 8, 16 |
| Warmups per thread count | 1 |
| Measured repeats | 10 |
| Iterations | 2 |
| Vector size | 100 |
| Window | 8 |
| Negative samples | 5 |
| Batch size | 17 |
| Disk streaming | False |
