#pragma once

#ifdef HAS_EXTERNAL_LOGGER
#include <logger.h>
#else

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace logger {

enum class Level { DEBUG, INFO, WARN, ERR };

namespace detail {

inline auto levelToString(Level level) -> const char * {
  switch (level) {
  case Level::DEBUG:
    return "DEBUG";
  case Level::INFO:
    return "INFO";
  case Level::WARN:
    return "WARN";
  case Level::ERR:
    return "ERROR";
  }
  return "INFO";
}

inline auto timestamp() -> std::string {
  using clock = std::chrono::system_clock;
  const auto now = clock::now();
  const std::time_t now_time = clock::to_time_t(now);
  std::tm tm_buf{};
#ifdef _WIN32
  localtime_s(&tm_buf, &now_time);
#else
  localtime_r(&now_time, &tm_buf);
#endif
  std::ostringstream stream;
  stream << std::put_time(&tm_buf, "%H:%M:%S");
  return stream.str();
}

inline auto logMutex() -> std::mutex & {
  static std::mutex mtx;
  return mtx;
}

inline void emit(Level level, std::string_view sender,
                 std::string_view message) {
  std::lock_guard<std::mutex> lock(logMutex());
  std::ostream &out_stream =
      (level == Level::WARN || level == Level::ERR) ? std::cerr : std::cout;
  out_stream << "[" << timestamp() << "][" << levelToString(level) << "]["
             << sender << "] " << message;
  if (message.empty() || message.back() != '\n') {
    out_stream << '\n';
  }
}

} // namespace detail

class LogStream {
public:
  LogStream(Level level, std::string_view sender)
      : level_(level), sender_(sender) {}

  ~LogStream() { detail::emit(level_, sender_, stream_.str()); }

  LogStream(const LogStream &) = delete;
  auto operator=(const LogStream &) -> LogStream & = delete;
  LogStream(LogStream &&) = default;
  auto operator=(LogStream &&) -> LogStream & = default;

  template <typename ValType> auto operator<<(const ValType &val) -> LogStream & {
    stream_ << val;
    return *this;
  }

  auto operator<<(std::ostream &(*manip)(std::ostream &)) -> LogStream & {
    stream_ << manip;
    return *this;
  }

private:
  Level level_;
  std::string sender_;
  std::ostringstream stream_;
};

[[nodiscard]] inline auto debug(std::string_view sender) -> LogStream {
  return {Level::DEBUG, sender};
}

[[nodiscard]] inline auto info(std::string_view sender) -> LogStream {
  return {Level::INFO, sender};
}

[[nodiscard]] inline auto warn(std::string_view sender) -> LogStream {
  return {Level::WARN, sender};
}

[[nodiscard]] inline auto err(std::string_view sender) -> LogStream {
  return {Level::ERR, sender};
}

} // namespace logger

#endif // HAS_EXTERNAL_LOGGER
