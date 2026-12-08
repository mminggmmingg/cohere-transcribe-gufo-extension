#include "packed_weights.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace cohere_transcribe {
namespace {

constexpr std::size_t kPiece = std::size_t(4) << 20;  // one read
constexpr std::size_t kBlock = std::size_t(64)
                               << 10;  // zero blocks are left out
constexpr std::size_t kHuge = std::size_t(2) << 20, kPage = 4096;
constexpr int kReaders = 8;
constexpr char kMagic[8] = {'C', 'T', 'N', 'P', 'U', 'W', '0', '2'};

// The first page; the piece table and the arenas' manifests follow, then the
// pieces at page offsets.
struct Header {
  char magic[8];
  char key[256];
  std::uint64_t sizes[2];
  std::uint64_t pieces;
  std::uint64_t manifests[2];  // words
};

std::size_t RoundUp(std::size_t n, std::size_t unit) {
  return (n + unit - 1) / unit * unit;
}

[[noreturn]] void Fail(const std::string& what) {
  throw std::system_error(errno, std::generic_category(), what);
}

struct File {
  int fd;
  ~File() {
    if (fd >= 0)
      close(fd);
  }
};

void WriteAll(int fd, const void* data, std::size_t bytes, std::size_t at) {
  const auto* p = static_cast<const char*>(data);
  while (bytes > 0) {
    const ssize_t n = pwrite(fd, p, bytes, off_t(at));
    if (n <= 0)
      Fail("cannot write the packed weights");
    p += n;
    at += std::size_t(n);
    bytes -= std::size_t(n);
  }
}

}  // namespace

PackedWeights::PackedWeights(std::filesystem::path file, std::string key)
    : file_(std::move(file)), key_(std::move(key)) {
  if (key_.size() >= sizeof(Header::key))
    throw std::invalid_argument("the packed weights' key is too long");
}

PackedWeights::~PackedWeights() {
  Release();
}

bool PackedWeights::Open() {
  const File file{open(file_.c_str(), O_RDONLY | O_CLOEXEC)};
  Header header{};
  struct stat info{};
  if (file.fd < 0 || fstat(file.fd, &info) != 0 ||
      pread(file.fd, &header, sizeof(header), 0) != ssize_t(sizeof(header)) ||
      std::memcmp(header.magic, kMagic, sizeof(kMagic)) != 0 ||
      std::string(header.key, strnlen(header.key, sizeof(header.key))) !=
          key_ ||
      header.pieces == 0 || header.pieces > 65536 ||
      header.manifests[0] > 65536 || header.manifests[1] > 65536)
    return false;
  std::vector<Piece> pieces(header.pieces);
  const std::size_t table = pieces.size() * sizeof(Piece);
  if (pread(file.fd, pieces.data(), table, kPage) != ssize_t(table))
    return false;
  std::array<std::vector<std::uint64_t>, 2> manifests;
  std::size_t at = kPage + table;
  for (int a = 0; a < 2; ++a) {
    manifests[a].resize(header.manifests[a]);
    const std::size_t bytes = manifests[a].size() * 8;
    if (pread(file.fd, manifests[a].data(), bytes, off_t(at)) != ssize_t(bytes))
      return false;
    at += bytes;
  }
  for (const Piece& p : pieces)
    if (p.arena > 1 || p.bytes == 0 || p.bytes > kPiece ||
        (p.bytes | p.offset | p.position) % kPage != 0 ||
        p.offset > header.sizes[p.arena] ||
        p.bytes > header.sizes[p.arena] - p.offset ||
        p.position + p.bytes > std::uint64_t(info.st_size))
      return false;
  sizes_ = {header.sizes[0], header.sizes[1]};
  manifests_ = std::move(manifests);
  pieces_ = std::move(pieces);
  return true;
}

void PackedWeights::Write(const Arenas& arenas) {
  Header header{};
  std::memcpy(header.magic, kMagic, sizeof(kMagic));
  key_.copy(header.key, sizeof(header.key) - 1);
  std::vector<Piece> pieces;
  std::array<std::vector<std::uint64_t>, 2> manifests;
  for (std::uint64_t a = 0; a < 2; ++a) {
    manifests[a] = arenas[a]->ArenaManifest();
    header.manifests[a] = manifests[a].size();
    const auto bytes = arenas[a]->arena();
    header.sizes[a] = RoundUp(arenas[a]->arena_used(), kHuge);
    const std::size_t end = std::min<std::size_t>(
        RoundUp(arenas[a]->arena_used(), kPage), bytes.size());
    // Outputs are padded to groups of 1,024, so much of the arena is zero.
    for (std::size_t at = 0; at < end; at += kBlock) {
      const auto block = bytes.subspan(at, std::min(kBlock, end - at));
      if (std::ranges::all_of(block,
                              [](std::byte b) { return b == std::byte{}; }))
        continue;
      Piece* last = pieces.empty() ? nullptr : &pieces.back();
      if (last && last->arena == a && last->offset + last->bytes == at &&
          last->bytes + block.size() <= kPiece)
        last->bytes += block.size();
      else
        pieces.push_back({a, at, block.size(), 0});
    }
  }
  header.pieces = pieces.size();
  const std::size_t table = pieces.size() * sizeof(Piece);
  std::size_t position =
      kPage +
      RoundUp(table + (manifests[0].size() + manifests[1].size()) * 8, kPage);
  for (Piece& p : pieces) {
    p.position = position;
    position += p.bytes;
  }
  std::filesystem::create_directories(
      std::filesystem::absolute(file_).parent_path());
  const std::string temporary = file_.string() + ".part";
  {
    const File file{open(temporary.c_str(),
                         O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644)};
    if (file.fd < 0)
      Fail("cannot create " + temporary);
    for (const Piece& p : pieces)
      WriteAll(file.fd, arenas[p.arena]->arena().data() + p.offset, p.bytes,
               p.position);
    WriteAll(file.fd, pieces.data(), table, kPage);
    WriteAll(file.fd, manifests[0].data(), manifests[0].size() * 8,
             kPage + table);
    WriteAll(file.fd, manifests[1].data(), manifests[1].size() * 8,
             kPage + table + manifests[0].size() * 8);
    WriteAll(file.fd, &header, sizeof(header), 0);
    if (fsync(file.fd) != 0)
      Fail("cannot write " + temporary);
    posix_fadvise(file.fd, 0, 0, POSIX_FADV_DONTNEED);
  }
  std::filesystem::rename(temporary, file_);
  sizes_ = {header.sizes[0], header.sizes[1]};
  manifests_ = std::move(manifests);
  pieces_ = std::move(pieces);
}

void PackedWeights::Load(const Arenas& arenas) {
  Release();
  const int fd = open(file_.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0)
    Fail("cannot open " + file_.string());
  File file{fd};
  mapped_ = sizes_[0] + sizes_[1] + kHuge;
  void* map = mmap(nullptr, mapped_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED)
    Fail("no memory for the weights");
  memory_ = static_cast<std::byte*>(map);
  arenas_ = arenas;
  try {
    std::byte* first = reinterpret_cast<std::byte*>(
        RoundUp(reinterpret_cast<std::uintptr_t>(memory_), kHuge));
    const std::size_t bytes = sizes_[0] + sizes_[1];
    madvise(first, bytes, MADV_HUGEPAGE);
    {
      // The NPU pins every page; touching them from several threads first is
      // faster than letting the driver do it alone.
      const std::size_t share = RoundUp(bytes / kReaders, kHuge);
      std::vector<std::jthread> touch;
      for (std::size_t at = 0; at < bytes; at += share)
        touch.emplace_back([=] {
          madvise(first + at, std::min(share, bytes - at), MADV_POPULATE_WRITE);
        });
    }
    try {
      arenas[0]->UseArena({first, sizes_[0]}, manifests_[0]);
      arenas[1]->UseArena({first + sizes_[0], sizes_[1]}, manifests_[1]);
    } catch (const gufo::npu::Error& e) {
      throw StaleWeights(e.what());
    }
    done_.assign(pieces_.size(), false);
    next_ = complete_ = 0;
    error_ = nullptr;
    for (int i = 0; i < kReaders; ++i) {
      const int copy = dup(fd);
      if (copy < 0)
        Fail("cannot read the weights");
      readers_.emplace_back([this, copy] {
        const File own{copy};
        Read(copy);
      });
    }
  } catch (...) {
    Release();
    throw;
  }
}

void PackedWeights::Read(int fd) {
  for (;;) {
    std::size_t i;
    {
      std::lock_guard lock(mutex_);
      if (error_ || next_ == pieces_.size())
        return;
      i = next_++;
    }
    try {
      const Piece& p = pieces_[i];
      std::byte* to = arenas_[p.arena]->arena().data() + p.offset;
      for (std::size_t got = 0; got < p.bytes;) {
        const ssize_t n =
            pread(fd, to + got, p.bytes - got, off_t(p.position + got));
        if (n <= 0)
          Fail("cannot read " + file_.string());
        got += std::size_t(n);
      }
      // Encrypted disks write through the CPU's cache, which the NPU ignores.
      arenas_[p.arena]->FlushArena(p.offset, p.bytes);
    } catch (...) {
      std::lock_guard lock(mutex_);
      error_ = std::current_exception();
      arrived_.notify_all();
      return;
    }
    std::lock_guard lock(mutex_);
    done_[i] = true;
    while (complete_ < done_.size() && done_[complete_])
      ++complete_;
    arrived_.notify_all();
  }
}

void PackedWeights::Wait(int index, std::size_t bytes) {
  std::unique_lock lock(mutex_);
  arrived_.wait(lock, [&] {
    if (error_ || complete_ == pieces_.size())
      return true;
    const Piece& p = pieces_[complete_];  // the first one still missing
    return p.arena > std::uint64_t(index) ||
           (p.arena == std::uint64_t(index) && p.offset >= bytes);
  });
  if (error_)
    std::rethrow_exception(error_);
}

void PackedWeights::Release() {
  {
    std::lock_guard lock(mutex_);
    next_ = pieces_.size();
  }
  readers_.clear();  // joins
  if (!memory_)
    return;
  for (auto* arena : arenas_)
    if (arena)
      arena->FreeArena();
  munmap(memory_, mapped_);
  memory_ = nullptr;
}

}  // namespace cohere_transcribe
