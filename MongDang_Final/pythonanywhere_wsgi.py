# PythonAnywhere 의 WSGI 설정 파일에 이 내용을 통째로 붙여 넣는다.
# (Web 탭 → "WSGI configuration file" 링크를 눌러 열고, 원래 내용을 지운 뒤 붙여 넣기)
# 아래 따옴표 안 두 군데만 내 값으로 바꾼다.
import os
import sys

os.environ["GEMINI_API_KEY"] = "여기에_Gemini_API_키"
os.environ["MONGDANG_PASSWORD"] = "여기에_앱에서_쓸_비밀번호"
os.environ["MONGDANG_SYNC"] = "1"  # 무료 서버는 백그라운드 작업을 못 해서, 분석을 요청 안에서 바로 처리한다

path = os.path.expanduser("~/mongdang")  # 몽당 파일을 올려 둔 폴더
if path not in sys.path:
    sys.path.insert(0, path)

import mongdang  # noqa: E402

mongdang.init_db()
application = mongdang.app  # PythonAnywhere 는 이 이름(application)을 찾아서 실행한다
