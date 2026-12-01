#include "api/cpp/dflash_prefix.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace lm = cann_local_lm::engine;

static void require(bool condition)
{
    if (!condition) throw std::runtime_error("DFlash round regression");
}

struct Scenario {
    lm::TokenId first = 1;
    std::vector<lm::TokenId> target;
    std::vector<lm::TokenId> draft;
    std::vector<size_t> rows_verified, rows_committed;
    size_t position = 0;
    bool reject_commit = false;
    enum Fault { None, ZeroRows, TooMany, ShortAcceptance, InvalidToken, TileBeyondFirstMismatch } fault=None;
};

class Verification final : public lm::DFlashVerification {
public:
    Verification(Scenario& run, size_t size) : run_(run), size_(size) {}
    lm::Status CommitPrefix(size_t n) override
    {
        require(n > 0 && n <= size_);
        if (run_.reject_commit) return lm::Status::FAILURE;
        run_.rows_committed.push_back(n);
        run_.position += n;
        return {};
    }
private:
    Scenario& run_;
    size_t size_;
};

class Request final : public lm::DFlashRequest, public lm::DFlashPrefixVerifier {
public:
    explicit Request(Scenario& run) : run_(run) {}
    lm::Status Propose(lm::TokenId anchor, size_t n, lm::TokenId* proposals) override
    {
        require(anchor == last() && run_.position + n <= run_.draft.size());
        std::copy_n(run_.draft.data()+run_.position, n, proposals);
        return {};
    }
    lm::Status Verify(const lm::TokenId*,size_t,lm::TokenId*,std::unique_ptr<lm::DFlashVerification>*) override
    {
        throw std::runtime_error("unexpected full verification");
    }
    lm::Status VerifyGreedyPrefix(const lm::TokenId* inputs, size_t rows, lm::TokenId* next, size_t* count,
                                  std::unique_ptr<lm::DFlashVerification>* txn) override
    {
        require(inputs[0] == last() && rows>0 && run_.position+rows<=run_.target.size());
        size_t evaluated=0;
        while(evaluated<rows) {
            const size_t i=evaluated++;
            next[i]=run_.target[run_.position+i];
            if(evaluated<rows && next[i]!=inputs[evaluated])break;
        }
        *count=evaluated;
        switch(run_.fault) {
            case Scenario::ZeroRows: *count=0; break;
            case Scenario::TooMany: *count=rows+1; break;
            case Scenario::ShortAcceptance: *count=1; break;
            case Scenario::InvalidToken: next[0]=248320; break;
            case Scenario::TileBeyondFirstMismatch:
                if (*count<rows && *count==1 && rows>=3) {
                    next[1]=run_.target[run_.position+1];
                    *count=2;
                    evaluated=2;
                }
                break;
            case Scenario::None: break;
        }
        run_.rows_verified.push_back(evaluated);
        *txn=std::make_unique<Verification>(run_,evaluated);
        return {};
    }
private:
    lm::TokenId last() const {return run_.position ? run_.target[run_.position-1] : run_.first;}
    Scenario& run_;
};

class Backend final : public lm::DFlashBackend {
public:
    Scenario run;
    size_t ContextCapacity() const noexcept override { return 2048; }
    size_t VocabularySize() const noexcept override { return 248320; }
    lm::Status Prefill(const std::vector<lm::TokenId>&, lm::TokenId* first,
                       std::unique_ptr<lm::DFlashRequest>* request) override
    {
        *first=run.first;
        *request=std::make_unique<Request>(run);
        return {};
    }
};

static void check(Scenario run, size_t budget, std::vector<lm::TokenId> expected,
                  size_t accepted, const std::vector<size_t>& verified, const std::vector<size_t>& committed)
{
    Backend backend;
    backend.run = std::move(run);
    std::vector<lm::TokenId> streamed;
    lm::DFlashTokenOptions opts;
    opts.max_new_tokens = budget;
    lm::DFlashTokenResult result;
    auto status=lm::GenerateDFlashPrefixTokens(backend, {9, 8}, opts, &result, [&](auto id){streamed.push_back(id);});
    require(status.ok() == (!backend.run.reject_commit && (backend.run.fault==Scenario::None || backend.run.fault==Scenario::TileBeyondFirstMismatch)));
    require(result.token_ids == expected && streamed == expected && result.accepted_proposals == accepted);
    require(backend.run.rows_verified == verified && backend.run.rows_committed == committed);
    const auto finish = !status.ok() ? lm::FinishReason::Error :
        expected.back()==248046 ? lm::FinishReason::StopToken : lm::FinishReason::MaxTokens;
    require(result.finish_reason==finish);
}

int main()
{
    constexpr lm::TokenId eos=248046;
    check({1,{2,3,4},{2,3}},4,{1,2,3,4},2,{3},{3});
    check({1,{2,3,4},{8,3}},4,{1,2,3,4},1,{1,2},{1,2});
    check({1,{2,3,4,5},{2,9,4}},5,{1,2,3,4,5},2,{2,2},{2,2});
    check({1,{2,eos,4},{2,eos}},4,{1,2,eos},2,{2},{2});
    check({1,{2,3,4},{eos,3}},4,{1,2,3,4},1,{1,2},{1,2});
    check({1,{eos,3,4},{2,3}},4,{1,eos},0,{1},{1});
    check({eos,{},{}},10,{eos},0,{},{});
    check({1,{},{}},1,{1},0,{},{});
    Scenario error{1,{2,3,4},{2,3}};
    error.reject_commit=true;
    check(error,4,{1},0,{3},{});
    std::vector<lm::TokenId> ids(36), expected{1};
    for (size_t i=0;i<ids.size();++i) ids[i]=2+i;
    expected.insert(expected.end(),ids.begin(),ids.end());
    check({1,ids,ids},37,expected,33,{16,16,4},{16,16,4});
    for(auto fault : {Scenario::ZeroRows,Scenario::TooMany,Scenario::ShortAcceptance,Scenario::InvalidToken}) {
        Scenario broken{1,{2,3,4},{2,3}};
        broken.fault=fault;
        check(broken,4,{1},0,{3},{});
    }
    Scenario tile{1,{2,3,4},{8,3}};
    tile.fault=Scenario::TileBeyondFirstMismatch;
    check(tile,4,{1,2,3,4},1,{2,2},{1,2});
    std::cout << "PASS 15 prefix verification cases\n";
}
