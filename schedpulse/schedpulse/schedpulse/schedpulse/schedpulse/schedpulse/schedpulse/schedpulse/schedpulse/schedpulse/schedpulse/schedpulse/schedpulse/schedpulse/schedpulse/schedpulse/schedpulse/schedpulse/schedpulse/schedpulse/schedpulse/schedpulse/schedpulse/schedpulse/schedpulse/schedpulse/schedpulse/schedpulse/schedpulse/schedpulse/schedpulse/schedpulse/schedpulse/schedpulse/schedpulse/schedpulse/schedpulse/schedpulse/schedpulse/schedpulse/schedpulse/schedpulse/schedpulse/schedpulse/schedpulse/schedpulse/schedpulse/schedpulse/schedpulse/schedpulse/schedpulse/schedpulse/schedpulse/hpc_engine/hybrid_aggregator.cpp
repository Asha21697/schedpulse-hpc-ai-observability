#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <cstddef>
#include <cmath>

struct TraceRow {
    int job_id;
    int node_id;
    int queue_depth;
    int contention;
    double req_cpu;
    double used_cpu;
    double req_mem;
    double used_mem;
    double cpu_util;
    double io_wait;
    double wait_time;
};

struct FeatureOut {
    int job_id;
    int node_id;
    int queue_depth;
    int contention;
    double cpu_waste_ratio;
    double mem_waste_ratio;
    double rolling_cpu_avg;
    double pressure_index;
    double wait_time;
};

static long parse_long_safe(const std::string& s, long def_val = 0) {
    if (s.empty()) return def_val;
    char* endp = nullptr;
    long v = std::strtol(s.c_str(), &endp, 10);
    return (endp == s.c_str()) ? def_val : v;
}

static double parse_double_safe(const std::string& s, double def_val = 0.0) {
    if (s.empty()) return def_val;
    char* endp = nullptr;
    double v = std::strtod(s.c_str(), &endp);
    return (endp == s.c_str()) ? def_val : v;
}

static std::vector<TraceRow> load_csv(const std::string& path) {
    std::vector<TraceRow> rows;
    std::ifstream file(path);
    if (!file.is_open()) return rows;
    std::string line;
    if (!std::getline(file, line)) return rows;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> cols;
        cols.reserve(11);
        while (std::getline(ss, item, ',')) {
            cols.push_back(item);
        }
        if (cols.size() < 11) continue;
        TraceRow r;
        r.job_id      = static_cast<int>(parse_long_safe(cols[0]));
        r.node_id     = static_cast<int>(parse_long_safe(cols[1]));
        r.queue_depth = static_cast<int>(parse_long_safe(cols[2]));
        r.req_cpu     = parse_double_safe(cols[3]);
        r.used_cpu    = parse_double_safe(cols[4]);
        r.req_mem     = parse_double_safe(cols[5]);
        r.used_mem    = parse_double_safe(cols[6]);
        r.cpu_util    = parse_double_safe(cols[7]);
        r.io_wait     = parse_double_safe(cols[8]);
        r.wait_time   = parse_double_safe(cols[9]);
        r.contention  = static_cast<int>(parse_long_safe(cols[10]));
        rows.push_back(r);
    }
    return rows;
}

static void compute_range(const std::vector<TraceRow>& in, std::vector<FeatureOut>& out,
                          size_t start, size_t end, int num_threads) {
    const size_t WIN = 32;
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (size_t i = start; i < end; ++i) {
        size_t w_start = (i >= WIN) ? (i - WIN) : 0;
        double sum_cpu = 0.0, sum_io = 0.0;
        for (size_t k = w_start; k <= i; ++k) {
            sum_cpu += in[k].cpu_util;
            sum_io  += in[k].io_wait;
        }
        double count = static_cast<double>(i - w_start + 1);
        double avg_cpu = sum_cpu / count;
        double avg_io  = sum_io / count;

        const int HEAVY_ITERS = 128;
        double base_signal = 0.01 * avg_cpu + 0.02 * avg_io + 0.05 * static_cast<double>(in[i].queue_depth);
        double acc = 0.0;
        for (int m = 1; m <= HEAVY_ITERS; ++m) {
            double x = base_signal + 0.013 * static_cast<double>(m);
            acc += std::sin(x) * std::cos(0.5 * x) + 0.001 * (x * x);
        }

        FeatureOut f;
        f.job_id = in[i].job_id;
        f.node_id = in[i].node_id;
        f.queue_depth = in[i].queue_depth;
        f.contention = in[i].contention;
        f.cpu_waste_ratio = (in[i].req_cpu > 0.0) ? std::max(0.0, (in[i].req_cpu - in[i].used_cpu) / in[i].req_cpu) : 0.0;
        f.mem_waste_ratio = (in[i].req_mem > 0.0) ? std::max(0.0, (in[i].req_mem - in[i].used_mem) / in[i].req_mem) : 0.0;
        f.rolling_cpu_avg = avg_cpu;
        f.pressure_index  = 0.5 * avg_cpu + 1.5 * avg_io + 2.0 * in[i].queue_depth + (acc * 1e-4);
        f.wait_time       = in[i].wait_time;
        out[i] = f;
    }
}

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::string input_csv = (argc > 1) ? argv[1] : "data/raw/cluster_traces.csv";
    int omp_threads = (argc > 2) ? static_cast<int>(parse_long_safe(argv[2], 2)) : 2;
    if (omp_threads < 1) omp_threads = 1;

    auto rows = load_csv(input_csv);
    size_t N = rows.size();
    std::vector<FeatureOut> features(N);

    double t_serial = 0.0, t_omp = 0.0;
    if (rank == 0 && N > 0) {
        double s0 = MPI_Wtime();
        compute_range(rows, features, 0, N, 1);
        t_serial = MPI_Wtime() - s0;

        double o0 = MPI_Wtime();
        compute_range(rows, features, 0, N, omp_threads);
        t_omp = MPI_Wtime() - o0;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double h0 = MPI_Wtime();

    size_t chunk = (size > 0) ? (N / static_cast<size_t>(size)) : N;
    size_t start = static_cast<size_t>(rank) * chunk;
    size_t end   = (rank == size - 1) ? N : (start + chunk);
    if (start > N) start = N;
    if (end > N) end = N;

    compute_range(rows, features, start, end, omp_threads);

    double local_waste_sum = 0.0;
    for (size_t i = start; i < end; ++i) {
        local_waste_sum += features[i].mem_waste_ratio;
    }
    double global_waste_sum = 0.0;
    MPI_Reduce(&local_waste_sum, &global_waste_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    int local_count = static_cast<int>(end - start);
    std::vector<int> recv_counts(size, 0), displs(size, 0);
    MPI_Gather(&local_count, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    int elem_bytes = static_cast<int>(sizeof(FeatureOut));
    std::vector<int> byte_counts(size, 0), byte_displs(size, 0);
    if (rank == 0) {
        int offset = 0;
        for (int r = 0; r < size; ++r) {
            byte_counts[r] = recv_counts[r] * elem_bytes;
            byte_displs[r] = offset;
            offset += byte_counts[r];
        }
    }

    std::vector<FeatureOut> gathered(rank == 0 ? N : 0);
    char* send_ptr = (local_count > 0) ? reinterpret_cast<char*>(&features[start]) : nullptr;
    char* recv_ptr = (rank == 0 && N > 0) ? reinterpret_cast<char*>(gathered.data()) : nullptr;

    MPI_Gatherv(send_ptr, local_count * elem_bytes, MPI_BYTE,
                recv_ptr, byte_counts.data(), byte_displs.data(), MPI_BYTE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_hybrid = MPI_Wtime() - h0;

    if (rank == 0) {
        std::ofstream fout("/home/master/schedpulse/data/processed/features.csv");
        fout << "job_id,node_id,queue_depth,cpu_waste_ratio,mem_waste_ratio,rolling_cpu_avg,pressure_index,wait_time,contention\n";
        for (const auto& f : gathered) {
            fout << f.job_id << "," << f.node_id << "," << f.queue_depth << ","
                 << f.cpu_waste_ratio << "," << f.mem_waste_ratio << ","
                 << f.rolling_cpu_avg << "," << f.pressure_index << ","
                 << f.wait_time << "," << f.contention << "\n";
        }

        double omp_sp = (t_omp > 1e-12) ? (t_serial / t_omp) : 1.0;
        double hyb_sp = (t_hybrid > 1e-12) ? (t_serial / t_hybrid) : 1.0;
        double avg_waste_pct = (N > 0) ? ((global_waste_sum / static_cast<double>(N)) * 100.0) : 0.0;

        std::ofstream bjson("/home/master/schedpulse/data/processed/benchmark.json");
        bjson << std::fixed << std::setprecision(5)
              << "{\n"
              << "  \"records\": " << N << ",\n"
              << "  \"mpi_ranks\": " << size << ",\n"
              << "  \"omp_threads_per_rank\": " << omp_threads << ",\n"
              << "  \"serial_sec\": " << t_serial << ",\n"
              << "  \"openmp_sec\": " << t_omp << ",\n"
              << "  \"hybrid_mpi_omp_sec\": " << t_hybrid << ",\n"
              << "  \"openmp_speedup\": " << omp_sp << ",\n"
              << "  \"hybrid_speedup\": " << hyb_sp << ",\n"
              << "  \"avg_cluster_mem_waste_pct\": " << avg_waste_pct << "\n"
              << "}\n";

        std::cout << "=== SchedPulse Hybrid Benchmark ===\n"
                  << "Records: " << N << " | Ranks: " << size << " | OMP Threads: " << omp_threads << "\n"
                  << "Serial: " << t_serial << "s | OpenMP: " << t_omp
                  << "s (" << omp_sp << "x) | Hybrid MPI+OpenMP: "
                  << t_hybrid << "s (" << hyb_sp << "x)\n";
    }

    MPI_Finalize();
    return 0;
}
