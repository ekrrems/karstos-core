#pragma once
// Minimal --key value / --flag parser for the command line tools.
#include <cstdlib>
#include <map>
#include <string>

struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) continue;
      a = a.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
        kv[a] = argv[++i];
      else
        kv[a] = "1";
    }
  }
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d = "") const { return has(k) ? kv.at(k) : d; }
  int i(const std::string& k, int d) const { return has(k) ? std::atoi(kv.at(k).c_str()) : d; }
  double f(const std::string& k, double d) const { return has(k) ? std::atof(kv.at(k).c_str()) : d; }
};
