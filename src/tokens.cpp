#include "hooks.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <print>
#include <ranges>
#include <sstream>

void die(const std::string & s) {
    std::println(stderr, "error: {}", s);
    std::fflush(nullptr);
    std::_Exit(1); // the cleanup of std::exit would free memory that Cap::job still reads
}

std::vector<std::string> split(const std::string & s) {
    std::vector<std::string> parts;
    std::istringstream in(s);
    for (std::string part; std::getline(in, part, ',');)
        parts.push_back(part);
    return parts;
}

std::vector<llama_token> read_tokens(const std::string & path) {
    std::ifstream in(path);
    const std::string txt(std::istreambuf_iterator<char>(in), {});
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    std::vector<llama_token> toks;
    for (const auto part :
         txt | std::views::chunk_by([&](char a, char b) { return digit(a) == digit(b); }))
        if (digit(part.front()))
            parse_number(std::string_view(part), toks.emplace_back(), path);
    if (toks.empty())
        die("no token ids in " + path);
    return toks;
}

std::optional<size_t> earlier_copy(std::span<const llama_token> toks, size_t answer) {
    if (toks.size() <= answer + REPEAT)
        return {};
    const auto copy =
        std::ranges::search(toks.first(toks.size() - 1).subspan(answer), toks.last(REPEAT));
    if (copy.empty())
        return {};
    return copy.begin() - toks.begin();
}
