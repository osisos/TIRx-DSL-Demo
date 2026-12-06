#include <cstdio>
#include <string_view>
#include <unordered_map>

using MatchTarget = bool (*)(std::string_view);
using FragmentCheck = bool (*)(int);

auto &Checks() {
  static std::unordered_map<MatchTarget, FragmentCheck> checks;
  return checks;
}

bool MatchCudaReduceTarget(std::string_view target) { return target == "cuda"; }

struct Reduce {
  static bool CanLowerFragment(int threads) {
    std::puts("3. CanLowerFragment called");
    return threads > 0;  // 简化检查，只演示调用机制。
  }
};

bool RegisterReduceFragmentCheck(MatchTarget match, FragmentCheck check) {
  std::puts("1. register callback");
  return Checks().emplace(match, check).second;
}

const bool registered =
    RegisterReduceFragmentCheck(MatchCudaReduceTarget, Reduce::CanLowerFragment);

int main() {
  std::puts("2. select backend and look up callback");
  MatchTarget match = MatchCudaReduceTarget;  // 示例只有一个候选后端。
  if (!match("cuda")) return 1;
  auto it = Checks().find(match);
  if (it == Checks().end()) return 1;
  bool ok = it->second(32);
  std::printf("4. result = %s\n", ok ? "true" : "false");
}
