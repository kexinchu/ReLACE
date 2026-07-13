// OOD-DiskANN: Post-build graph enhancement using training queries
// Reference: "OOD-DiskANN: Efficient and Scalable Graph ANNS for
//             Out-of-Distribution Queries" (arXiv:2211.12850)
//
// Usage:
//   ./ood_enhance_index --data_type float --dist_fn mips
//     --index_path_prefix <path> --train_query_file <path>
//     --output_index_prefix <path> [-R 64] [-L 100] [-T 64]

#include <omp.h>
#include <string.h>
#include <boost/program_options.hpp>
#include <iostream>

#include "index.h"
#include "utils.h"

namespace po = boost::program_options;

template <typename T>
int enhance_index(diskann::Metric &metric, const std::string &index_path,
                  const std::string &train_query_file,
                  const std::string &output_path, unsigned R, unsigned L,
                  unsigned num_threads) {
  // Load training queries
  T      *train_queries = nullptr;
  size_t  nq, dim, aligned_dim;
  diskann::load_aligned_bin<T>(train_query_file, train_queries, nq, dim,
                               aligned_dim);
  std::cout << "Loaded " << nq << " training queries, dim=" << dim << std::endl;

  // Create and load index
  diskann::Index<T, uint32_t> index(metric, dim, 0, false, false);
  index.load(index_path.c_str(), num_threads, L);
  std::cout << "Index loaded from: " << index_path << std::endl;

  // Run OOD enhancement
  index.ood_enhance(train_queries, nq, dim, R, L);

  // Save enhanced index
  index.save(output_path.c_str());
  std::cout << "Enhanced index saved to: " << output_path << std::endl;

  diskann::aligned_free(train_queries);
  return 0;
}

int main(int argc, char **argv) {
  std::string data_type, dist_fn, index_path, train_query_file, output_path;
  unsigned    num_threads, R, L;

  po::options_description desc{"Arguments"};
  try {
    desc.add_options()("help,h", "Print information on arguments");
    desc.add_options()("data_type",
                       po::value<std::string>(&data_type)->required(),
                       "data type <int8/uint8/float>");
    desc.add_options()("dist_fn",
                       po::value<std::string>(&dist_fn)->required(),
                       "distance function <l2/mips/cosine>");
    desc.add_options()("index_path_prefix",
                       po::value<std::string>(&index_path)->required(),
                       "Path prefix of the built index to enhance");
    desc.add_options()("train_query_file",
                       po::value<std::string>(&train_query_file)->required(),
                       "Training query file (.fbin)");
    desc.add_options()("output_index_prefix",
                       po::value<std::string>(&output_path)->required(),
                       "Output path prefix for the enhanced index");
    desc.add_options()("R", po::value<unsigned>(&R)->default_value(64),
                       "Max graph degree (same as build R)");
    desc.add_options()("L", po::value<unsigned>(&L)->default_value(100),
                       "Search list size for enhancement");
    desc.add_options()("num_threads,T",
                       po::value<unsigned>(&num_threads)
                           ->default_value(omp_get_num_procs()),
                       "Number of threads");

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    if (vm.count("help")) {
      std::cout << desc;
      return 0;
    }
    po::notify(vm);
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return -1;
  }

  diskann::Metric metric;
  if (dist_fn == "mips" && data_type == "float") {
    metric = diskann::Metric::INNER_PRODUCT;
  } else if (dist_fn == "l2") {
    metric = diskann::Metric::L2;
  } else if (dist_fn == "cosine") {
    metric = diskann::Metric::COSINE;
  } else {
    std::cerr << "Unsupported dist_fn/data_type combination." << std::endl;
    return -1;
  }

  try {
    if (data_type == "float") {
      return enhance_index<float>(metric, index_path, train_query_file,
                                  output_path, R, L, num_threads);
    } else if (data_type == "uint8") {
      return enhance_index<uint8_t>(metric, index_path, train_query_file,
                                    output_path, R, L, num_threads);
    } else if (data_type == "int8") {
      return enhance_index<int8_t>(metric, index_path, train_query_file,
                                   output_path, R, L, num_threads);
    } else {
      std::cerr << "Unsupported data type." << std::endl;
      return -1;
    }
  } catch (std::exception &e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return -1;
  }
}
