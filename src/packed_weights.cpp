#include "packed_weights.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <system_error>

namespace cohere_transcribe {
namespace {

constexpr std::size_t kPiece = std::size_t(4) << 20;  // one read
constexpr std::size_t kBlock = std::size_t(64)
                               << 10;  // zero blocks are left out
constexpr std::size_t kHuge = std::size_t(2) << 20, kPage = 4096;
constexpr std::size_t kMaxArena = std::size_t(2) << 30;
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
#ifdef _WIN32
  throw std::system_error(GetLastError(), std::system_category(), what);
#else
  throw std::system_error(errno, std::generic_category(), what);
#endif
}

}  // namespace

class PackedWeights::File {
public:
  enum Mode { kRead, kStream, kCreate };

  File(const std::filesystem::path& path, Mode mode) {
#ifdef _WIN32
    // Buffered IO works with any Windows volume sector size and XRT buffer.
    handle_ = CreateFileW(
        path.c_str(), mode == kCreate ? GENERIC_WRITE : GENERIC_READ,
        mode == kCreate ? 0 : FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
        mode == kCreate ? CREATE_NEW : OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | (mode == kCreate ? 0 : FILE_FLAG_OVERLAPPED),
        nullptr);
#else
    const int flags = mode == kCreate ? O_WRONLY | O_CREAT | O_EXCL : O_RDONLY;
    fd_ = open(path.c_str(),
               flags | O_CLOEXEC | (mode == kStream ? O_DIRECT : 0), 0644);
#endif
  }

  ~File() {
    if (!valid())
      return;
#ifdef _WIN32
    CloseHandle(handle_);
#else
    close(fd_);
#endif
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  bool valid() const {
#ifdef _WIN32
    return handle_ != INVALID_HANDLE_VALUE;
#else
    return fd_ >= 0;
#endif
  }

  std::uint64_t Size() const {
#ifdef _WIN32
    LARGE_INTEGER size{};
    return GetFileSizeEx(handle_, &size) ? std::uint64_t(size.QuadPart) : 0;
#else
    struct stat info{};
    return fstat(fd_, &info) == 0 ? std::uint64_t(info.st_size) : 0;
#endif
  }

  bool ReadAt(void* data, std::size_t bytes, std::uint64_t at) const {
    auto* out = static_cast<std::byte*>(data);
#ifdef _WIN32
    if (bytes == 0)
      return true;
    const HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!event)
      return false;
    struct Event {
      HANDLE handle;
      ~Event() {
        const DWORD error = GetLastError();
        CloseHandle(handle);
        SetLastError(error);
      }
    } close_event{event};
#endif
    while (bytes > 0) {
#ifdef _WIN32
      OVERLAPPED operation{};
      operation.Offset = DWORD(at);
      operation.OffsetHigh = DWORD(at >> 32);
      operation.hEvent = event;
      DWORD n = 0;
      if (!ReadFile(handle_, out, DWORD(bytes), &n, &operation) &&
          (GetLastError() != ERROR_IO_PENDING ||
           !GetOverlappedResult(handle_, &operation, &n, TRUE)))
        return false;
      if (n == 0) {
        SetLastError(ERROR_HANDLE_EOF);
        return false;
      }
#else
      const ssize_t n = pread(fd_, out, bytes, off_t(at));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0) {
        if (n == 0)
          errno = EIO;
        return false;
      }
#endif
      out += n;
      at += std::size_t(n);
      bytes -= std::size_t(n);
    }
    return true;
  }

  void WriteAt(const void* data, std::size_t bytes, std::uint64_t at) const {
    const auto* in = static_cast<const std::byte*>(data);
#ifdef _WIN32
    LARGE_INTEGER offset{};
    offset.QuadPart = LONGLONG(at);
    if (!SetFilePointerEx(handle_, offset, nullptr, FILE_BEGIN))
      Fail("cannot seek in the packed weights");
#endif
    while (bytes > 0) {
#ifdef _WIN32
      DWORD n = 0;
      if (!WriteFile(handle_, in, DWORD(bytes), &n, nullptr))
        Fail("cannot write the packed weights");
      if (n == 0)
        throw std::runtime_error("short write to the packed weights");
#else
      const ssize_t n = pwrite(fd_, in, bytes, off_t(at));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        Fail("cannot write the packed weights");
      at += std::size_t(n);
#endif
      in += n;
      bytes -= std::size_t(n);
    }
  }

  void Flush() const {
#ifdef _WIN32
    if (!FlushFileBuffers(handle_))
      Fail("cannot flush the packed weights");
#else
    if (fsync(fd_) != 0)
      Fail("cannot flush the packed weights");
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
  }

private:
#ifdef _WIN32
  HANDLE handle_{INVALID_HANDLE_VALUE};
#else
  int fd_{-1};
#endif
};

PackedWeights::PackedWeights(std::filesystem::path file, std::string key)
    : file_(std::move(file)), key_(std::move(key)) {
  if (key_.size() >= sizeof(Header::key))
    throw std::invalid_argument("the packed weights' key is too long");
}

PackedWeights::~PackedWeights() {
  Release();
}

bool PackedWeights::Open() {
  const File file(file_, File::kRead);
  Header header{};
  if (!file.valid() || !file.ReadAt(&header, sizeof(header), 0) ||
      std::memcmp(header.magic, kMagic, sizeof(kMagic)) != 0 ||
      std::string_view(header.key, std::find(std::begin(header.key),
                                             std::end(header.key), '\0')) !=
          key_ ||
      header.pieces == 0 || header.pieces > 65536 ||
      std::ranges::any_of(header.sizes,
                          [](std::uint64_t size) {
                            return size == 0 || size > kMaxArena ||
                                   size % kHuge != 0;
                          }) ||
      std::ranges::any_of(header.manifests, [](std::uint64_t words) {
        return words == 0 || words > 65536;
      }))
    return false;
  std::vector<Piece> pieces(header.pieces);
  const std::size_t table = pieces.size() * sizeof(Piece);
  if (!file.ReadAt(pieces.data(), table, kPage))
    return false;
  std::array<std::vector<std::uint64_t>, 2> manifests;
  std::size_t at = kPage + table;
  for (int a = 0; a < 2; ++a) {
    manifests[a].resize(header.manifests[a]);
    const std::size_t bytes = manifests[a].size() * 8;
    if (!file.ReadAt(manifests[a].data(), bytes, at))
      return false;
    at += bytes;
  }
  const std::uint64_t length = file.Size();
  std::uint64_t position = RoundUp(at, kPage);
  std::uint64_t previous_arena = 0;
  std::array<std::uint64_t, 2> ends{};
  for (const Piece& p : pieces) {
    if (p.arena > 1 || p.bytes == 0 || p.bytes > kPiece ||
        p.arena < previous_arena || p.offset < ends[p.arena] ||
        (p.bytes | p.offset | p.position) % kPage != 0 ||
        p.offset > header.sizes[p.arena] ||
        p.bytes > header.sizes[p.arena] - p.offset || p.position != position ||
        p.position > length || p.bytes > length - p.position)
      return false;
    previous_arena = p.arena;
    ends[p.arena] = p.offset + p.bytes;
    position += p.bytes;
  }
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
  auto temporary = file_;
  temporary += "." + std::to_string(std::random_device{}()) + ".part";
  bool created = false;
  try {
    {
      const File file(temporary, File::kCreate);
      if (!file.valid())
        Fail("cannot create temporary packed weights");
      created = true;
      for (const Piece& p : pieces)
        file.WriteAt(arenas[p.arena]->arena().data() + p.offset, p.bytes,
                     p.position);
      file.WriteAt(pieces.data(), table, kPage);
      file.WriteAt(manifests[0].data(), manifests[0].size() * 8, kPage + table);
      file.WriteAt(manifests[1].data(), manifests[1].size() * 8,
                   kPage + table + manifests[0].size() * 8);
      file.WriteAt(&header, sizeof(header), 0);
      file.Flush();
    }
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), file_.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
      Fail("cannot publish the packed weights");
#else
    std::filesystem::rename(temporary, file_);
#endif
  } catch (...) {
    if (created) {
      std::error_code ignored;
      std::filesystem::remove(temporary, ignored);
    }
    throw;
  }
  sizes_ = {header.sizes[0], header.sizes[1]};
  manifests_ = std::move(manifests);
  pieces_ = std::move(pieces);
}

void PackedWeights::Load(const Arenas& arenas) {
  Release();
  const auto file = std::make_shared<File>(file_, File::kStream);
  if (!file->valid())
    Fail("cannot open the packed weights");
  mapped_ = sizes_[0] + sizes_[1] + kHuge;
#ifdef _WIN32
  void* map =
      VirtualAlloc(nullptr, mapped_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!map)
#else
  void* map = mmap(nullptr, mapped_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED)
#endif
    Fail("no memory for the weights");
  memory_ = static_cast<std::byte*>(map);
  arenas_ = arenas;
  try {
    std::byte* first = reinterpret_cast<std::byte*>(
        RoundUp(reinterpret_cast<std::uintptr_t>(memory_), kHuge));
#ifndef _WIN32
    const std::size_t bytes = sizes_[0] + sizes_[1];
    madvise(first, bytes, MADV_HUGEPAGE);
    {
      // The NPU pins every page; touching them from several threads first is
      // faster than letting the driver do it alone.
      const std::size_t share =
          RoundUp((bytes + kReaders - 1) / kReaders, kHuge);
      std::vector<std::jthread> touch;
      for (std::size_t at = 0; at < bytes; at += share)
        touch.emplace_back([=] {
          madvise(first + at, std::min(share, bytes - at), MADV_POPULATE_WRITE);
        });
    }
#endif
    try {
      arenas[0]->UseArena({first, sizes_[0]}, manifests_[0]);
      arenas[1]->UseArena({first + sizes_[0], sizes_[1]}, manifests_[1]);
    } catch (const gufo::npu::Error& e) {
      throw StaleWeights(e.what());
    }
    done_.assign(pieces_.size(), false);
    next_ = complete_ = 0;
    error_ = nullptr;
    for (int i = 0; i < kReaders; ++i)
      readers_.emplace_back([this, file] { Read(*file); });
  } catch (...) {
    Release();
    throw;
  }
}

void PackedWeights::Read(const File& file) {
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
      if (!file.ReadAt(to, p.bytes, p.position))
        Fail("cannot read the packed weights");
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
#ifdef _WIN32
  VirtualFree(memory_, 0, MEM_RELEASE);
#else
  munmap(memory_, mapped_);
#endif
  memory_ = nullptr;
}

}  // namespace cohere_transcribe
