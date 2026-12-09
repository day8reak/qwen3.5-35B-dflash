#include <dlfcn.h>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include "graph/operator_factory.h"
int main(int argc,char** argv){
    if(argc<3) return 2;
    if(!dlopen(argv[1],RTLD_NOW|RTLD_GLOBAL)){ std::cerr<<dlerror(); return 3; }
    if(!ge::OperatorFactory::IsExistOp(argv[2])) return 4;
    auto op=ge::OperatorFactory::CreateOperator("schema",argv[2]);
    std::map<ge::AscendString,ge::AscendString> attrs;
    op.GetAllIrAttrNamesAndTypes(attrs);
    for(const auto& attr:attrs) std::cout<<"a "<<attr.first.GetString()<<"\n";
    for (int i = 3; i < argc; ++i) {
        ge::TensorDesc port;
        if (op.TryGetInputDesc(argv[i], port) == ge::GRAPH_SUCCESS)
            std::cout << "i " << argv[i] << "\n";
    }
    op.BreakConnect();
    return 0;
}
