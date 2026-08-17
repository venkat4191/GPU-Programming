#include <iostream>
#include <cuda_runtime.h>

using namespace std;

int getCoresPerSM(int major, int minor)
{
    switch (major)
    {
        case 2:
            return (minor == 1) ? 48 : 32;

        case 3:
            return 192;

        case 5:
            return 128;

        case 6:
            if (minor == 0)
                return 64;
            return 128;

        case 7:
            return 64;

        case 8:
            if (minor == 0)
                return 64;
            if (minor == 6 || minor == 9)
                return 128;
            return 64;

        case 9:
            return 128;

        default:
            return 128;
    }
}

int main()
{
    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess)
    {
        cerr << "CUDA Error: "
             << cudaGetErrorString(error)
             << endl;
        return 1;
    }

    cout << "Found " << deviceCount << " CUDA device(s)\n\n";

    for (int i = 0; i < deviceCount; i++)
    {
        cudaDeviceProp prop;

        error = cudaGetDeviceProperties(&prop, i);

        if (error != cudaSuccess)
        {
            cerr << "Failed to get properties for device "
                 << i << ": "
                 << cudaGetErrorString(error)
                 << endl;
            continue;
        }

        int coresPerSM = getCoresPerSM(prop.major, prop.minor);
        int totalCores = prop.multiProcessorCount * coresPerSM;

        cout << "========================================\n";
        cout << "Device " << i << ": " << prop.name << endl;
        cout << "========================================\n";

        cout << "Compute Capability:          "
             << prop.major << "." << prop.minor << endl;

        cout << "Global Memory:               "
             << prop.totalGlobalMem / (1024 * 1024)
             << " MB" << endl;

        cout << "SM Count:                    "
             << prop.multiProcessorCount << endl;

        cout << "CUDA Cores Per SM:           "
             << coresPerSM << endl;

        cout << "Total CUDA Cores:            "
             << totalCores << endl;

        cout << "Clock Rate:                  "
             << prop.clockRate / 1000
             << " MHz" << endl;

        cout << "Memory Clock Rate:           "
             << prop.memoryClockRate / 1000
             << " MHz" << endl;

        cout << "Memory Bus Width:            "
             << prop.memoryBusWidth
             << " bits" << endl;

        cout << "L2 Cache Size:               "
             << prop.l2CacheSize / 1024
             << " KB" << endl;

        cout << "\n--- Thread & Block Limits ---\n";

        cout << "Warp Size:                   "
             << prop.warpSize << endl;

        cout << "Max Threads Per Block:       "
             << prop.maxThreadsPerBlock << endl;

        cout << "Max Threads Per SM:          "
             << prop.maxThreadsPerMultiProcessor << endl;

        cout << "Max Block Dimensions:        "
             << prop.maxThreadsDim[0] << " x "
             << prop.maxThreadsDim[1] << " x "
             << prop.maxThreadsDim[2] << endl;

        cout << "Max Grid Dimensions:         "
             << prop.maxGridSize[0] << " x "
             << prop.maxGridSize[1] << " x "
             << prop.maxGridSize[2] << endl;

        cout << "\n--- Memory Resources ---\n";

        cout << "Shared Memory Per Block:     "
             << prop.sharedMemPerBlock / 1024
             << " KB" << endl;

        cout << "Shared Memory Per SM:        "
             << prop.sharedMemPerMultiprocessor / 1024
             << " KB" << endl;

        cout << "Registers Per Block:         "
             << prop.regsPerBlock << endl;

        cout << "Registers Per SM:            "
             << prop.regsPerMultiprocessor << endl;

        cout << "\n--- Execution Features ---\n";

        cout << "Concurrent Kernels:          "
             << (prop.concurrentKernels ? "Yes" : "No")
             << endl;

        cout << "Async Engines:               "
             << prop.asyncEngineCount << endl;

        cout << endl;
    }

    return 0;
}
