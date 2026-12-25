#include "recover_untagged.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    const auto candidate = mt::recover_untagged("[0.00] test words [1.00]", 1.);
    if (!candidate || candidate->text != "test words" || !candidate->speaker.empty()) return 1;
    for (const char *bad : {"", "[", "hello", "[0.00][S01]OK[1.00]",
         "[0.00] [1.00]", "[0.00]x[0.00]", "[1.00]x[0.50]", "[0.00]x[3.10]",
         "[0.00]x[1.00][1.00]y[2.00]", "[0.00]x[1.00] junk", "[0.00]x",
         "[0.00]<|end|>[1.00]", "[0.00]x\n[1.00]", "[.00]x[1.00]"}) {
        if (mt::recover_untagged(bad, 3.)) return 2;
    }
    const std::string labeled = "[0.00][S01]alpha[1.00][1.05][S02]beta[2.93]";
    if (mt::parse_with_untagged_recovery(labeled, 3.) != mt::parse_transcript(labeled)) return 5;
    const auto plain = mt::parse_with_untagged_recovery("[0.10] café [1.10]", 2.);
    if (plain.size()!=1 || !plain[0].speaker.empty() || plain[0].text!="café" ||
        plain[0].start!=0.1 || plain[0].end!=1.1) return 6;
    if (!mt::parse_with_untagged_recovery("[0.10]lost[1.10]", 1.).empty() ||
        !mt::parse_with_untagged_recovery("", 3.).empty() ||
        !mt::parse_with_untagged_recovery("[0.00]x[1.00]", NAN).empty()) return 7;
    for (int i=1; i<argc; ++i) {
        std::ifstream in(argv[i]);
        std::string text;
        if (!std::getline(in,text) || in.peek()!=EOF) return 3;
        const auto standard = mt::parse_transcript(text);
        const auto recovered = mt::recover_untagged(text, 6.368063);
        if (!standard.empty() || !recovered || !recovered->speaker.empty()) return 4;
        std::cout << argv[i] << " strict=0 recovered=1 start=" << recovered->start
                  << " end=" << recovered->end << " bytes=" << recovered->text.size() << "\n";
    }
    std::cout << "Single-utterance checks passed\n";
}
