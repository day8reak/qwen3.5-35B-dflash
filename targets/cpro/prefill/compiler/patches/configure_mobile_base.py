"""Configure just the GE library that emits a mobile OMC using its release target definition."""
from pathlib import Path
import subprocess
import sys


def extract(text, start, end):
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


def stage(repo, dest, work, metadef=None):
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if revision != 'fd210281b1a61df8dbc1e1ec5cd79581250ec8e3':
        raise ValueError('Unexpected GE source revision')
    dest.mkdir(exist_ok=True)
    for node in repo.iterdir():
        if node.name not in ('.git','base','CMakeLists.txt','third_party') and not (dest/node.name).exists():
            (dest/node.name).symlink_to(node)
    base = dest/'base'
    base.mkdir(exist_ok=True)
    for node in (repo/'base').iterdir():
        if node.name!='CMakeLists.txt' and not (base/node.name).exists():
            (base/node.name).symlink_to(node)
    root = (repo/'CMakeLists.txt').read_text().split('include(cmake/find_3rd_party_packages.cmake)',1)[0]
    root += '''
foreach(dep json openssl protobuf)
    add_cann_third_party(${dep})
endforeach()
foreach(dep securec runtime mmpa msprof error_manager adump aicpu unified_dlog platform acl_rt atrace metadef)
    find_cann_package(${dep} MODULE REQUIRED)
endforeach()
set(GE_METADEF_DIR ${AIR_CODE_DIR}/graph_metadef)
set(GE_METADEF_INC_DIR ${AIR_CODE_DIR}/inc/graph_metadef)
set(METADEF_PROTO_DIR ${GE_METADEF_DIR}/proto)
link_directories(${ASCEND_INSTALL_PATH}/lib64)
add_subdirectory(inc/graph_metadef)
'''
    compiler = subprocess.check_output(['git','show','HEAD:compiler/CMakeLists.txt'],cwd=repo,text=True)
    root += extract(compiler,'set(GRAPHENGINE_PROTO_LIST','set(GE_FUSION_MODEL_PROTO_SRCS')
    root += '\nadd_subdirectory(base)\n'
    if metadef is not None:
        # This GE revision's public graph.h uses C_GraphKind from its companion
        # metadef repository. The November mobile SDK predates that declaration.
        version = 'ce9755051316d6ebbcf1d95bdc6ff53e4c692559'
        header = 'inc/external/graph/c_types.h'
        data = subprocess.check_output(['git', 'show', version + ':' + header], cwd=metadef)
        if b'} C_GraphKind;' not in data:
            raise ValueError('The companion metadef header does not declare the graph kind')
        target = dest/'metadef-release-include/graph/c_types.h'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)
        # Some SDK headers include c_types.h relative to their own directory.
        # Load the complete matching public declaration before those headers.
        root += 'target_compile_options(ge_common_base PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/metadef-release-include/graph/c_types.h")\n'
    (dest/'CMakeLists.txt').write_text(root)
    release = (repo/'base/CMakeLists.txt').read_text()
    declarations = release.split('set(SRC_LIST',1)[0]
    declarations += extract(release,'set(SRC_BASE_LIST','############ libge_common.so')
    declarations += extract(release,'############ libge_common_base.so','############ libom2_generator.so')
    assert declarations.count('if (NOT ENABLE_D AND NOT ENABLE_ACL)')==1
    (base/'CMakeLists.txt').write_text(declarations+'\nendif()\n')
    work.mkdir(exist_ok=True)


if __name__=='__main__':
    stage(*map(Path,sys.argv[1:]))
