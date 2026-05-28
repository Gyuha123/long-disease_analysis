import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================
# 1. 페이지 기본 설정 및 폰트 세팅
# ==========================================
st.set_page_config(page_title="폐암 환자 군집 분석 시스템", layout="wide")
st.title("🫁 폐암 환자 데이터 분석 및 예측 시스템")
st.markdown("---")

# 윈도우 환경에서 한글 깨짐 방지를 위한 맑은 고딕 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 기호 깨짐 방지

# 파일 경로 정의 (사용자 로컬 경로)
BASE_DIR = r"C:\Users\COMPUTER MID\Desktop\info"
CSV_PATH = os.path.join(BASE_DIR, "dataset.csv")

# ==========================================
# 2. 데이터 로드 및 새 모델 실시간 학습 함수
# ==========================================
@st.cache_data
def load_and_process_data():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        
        # 사이드바에 현재 불러온 CSV의 실제 컬럼명을 띄워줌 (디버깅용)
        st.sidebar.markdown("### 📁 CSV 원본 컬럼 목록")
        st.sidebar.write(list(df.columns))
        
        # 컬럼명 좌우 공백 제거 및 대문자 변환
        df.columns = df.columns.str.strip().str.upper()
        
        # 새로 가져오신 dataset.csv의 실제 영문 컬럼을 직관적인 한글로 매핑
        rename_dict = {
            'AGE': '나이',
            'SMOKING': '흡연여부',
            'YELLOW_FINGERS': '노란손가락여부',
            'ALCOHOL_CONSUMING': '음주여부',
            'CHRONIC_DISEASE': '만성질환여부',
            'CHEST_PAIN': '가슴통증여부',
            'LUNG_CANCER': '결과'
        }
        df = df.rename(columns=rename_dict)
        
        # '결과' 데이터가 문자열(YES/NO)일 경우 숫자로 인코딩 (1: 발병, 0: 정상)
        if '결과' in df.columns and df['결과'].dtype == 'object':
            df['결과'] = df['결과'].map({'YES': 1, 'NO': 0})
            
        return df
    else:
        st.error(f"데이터 파일을 찾을 수 없습니다: {CSV_PATH}")
        return None

df = load_and_process_data()

# ==========================================
# 3. 메인 비즈니스 로직 및 화면 구성
# ==========================================
if df is not None:
    # 🚨 새 데이터셋에서 가장 연관성이 높은 핵심 독립변수 4개 정의
    # (새 데이터셋 구조에 맞추어 완전히 호환되도록 구성)
    required_cols = ["노란손가락여부", "흡연여부", "나이", "음주여부"]
    
    # 데이터프레임 내에 필수 컬럼이 모두 존재하는지 검증
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        st.error(f"❌ 데이터프레임에 필요한 컬럼 {missing_cols}이(가) 존재하지 않습니다.")
    else:
        # 외부 pkl 파일 대신, 새 데이터셋을 기반으로 실시간 스케일러와 KMeans 모델 생성 (충돌 방지)
        X = df[required_cols]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 코랩 원본 코드의 설정값(K=2, random_state=42) 그대로 반영
        model = KMeans(n_clusters=2, random_state=42)
        df['cluster'] = model.fit_predict(X_scaled)

        # 화면을 좌우 2개의 컬럼으로 분할 (비율 1 : 1.2)
        col1, col2 = st.columns([1, 1.2])

        # ------------------------------------------
        # [왼쪽 영역] 신규 사용자 입력 및 예측 시스템
        # ------------------------------------------
        with col1:
            st.subheader("📋 신규 환자 정보 입력")
            st.write("진단하고자 하는 환자의 정보를 입력해 주세요.")
            
            # 새 데이터셋의 값 특성(1: 없음/아님, 2: 있음/맞음)에 맞춘 라디오 버튼 및 슬라이더 구성
            yellow_fingers_ui = st.radio("노란 손가락 여부", options=["아님 (1)", "맞음 (2)"], index=0)
            smoking_ui = st.radio("흡연 여부", options=["비흡연 (1)", "흡연 (2)"], index=1)
            age = st.slider("나이 (세)", min_value=int(df['나이'].min()), max_value=int(df['나이'].max()), value=50)
            alcohol_ui = st.radio("음주 여부", options=["적음/안함 (1)", "많음/함 (2)"], index=0)
            
            # UI 문자열에서 숫자 값(1 또는 2)만 추출하여 모델에 전달할 데이터 구성
            area_q = 1.0 if "아님" in yellow_fingers_ui else 2.0
            smokes = 1.0 if "비흡연" in smoking_ui else 2.0
            alchohol = 1.0 if "적음" in alcohol_ui else 2.0
            
            st.markdown("---")
            
            # 예측용 데이터프레임 생성 (정확히 4개 컬럼 순서 지정)
            new_patient = pd.DataFrame(
                [[area_q, smokes, age, alchohol]], 
                columns=required_cols
            )
            
            # 예측 버튼 클릭 핸들링
            if st.button("🔮 환자 군집 예측하기", type="primary", use_container_width=True):
                new_patient_scaled = scaler.transform(new_patient)
                pred_cluster = model.predict(new_patient_scaled)[0]
                
                # 시각 효과 및 결과 출력
                st.balloons()
                st.success(f"🎯 **분석 결과**: 이 환자는 **[{pred_cluster}번 군집]**에 속합니다.")
                
                # 그래프 연동을 위한 세션 상태 저장
                st.session_state['predicted'] = True
                st.session_state['new_smokes'] = smokes
                st.session_state['new_age'] = age
            else:
                if 'predicted' not in st.session_state:
                    st.session_state['predicted'] = False

        # ------------------------------------------
        # [오른쪽 영역] 시각화 대시보드 (산점도 그래프)
        # ------------------------------------------
        with col2:
            st.subheader("📊 폐암 환자 군집 분포도")
            
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # 배경에 깔릴 기존 데이터들 시각화
            scatter = ax.scatter(
                df['흡연여부'], df['나이'], 
                c=df['cluster'], cmap='Set1', alpha=0.6, s=100, label='기존 환자'
            )
            
            # 신규 환자 예측 결과가 있는 경우 검은색 대형 'X' 마커로 표기
            if st.session_state['predicted']:
                ax.scatter(
                    st.session_state['new_smokes'], st.session_state['new_age'], 
                    c='black', s=400, marker='X', label='신규 환자 위치'
                )
            
            ax.set_xlabel('흡연여부 (1: 비흡연 / 2: 흡연)')
            ax.set_ylabel('나이 (세)')
            ax.set_title('흡연여부 및 나이에 따른 환자 군집 분포 (K-Means)')
            ax.set_xticks([1, 2])
            ax.set_xticklabels(['비흡연', '흡연'])
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.5)
            
            # 스트림릿 화면에 그래프 출력
            st.pyplot(fig)
            
            # 군집 정보 검증용 크로스탭 요약 정보 제공
            if '결과' in df.columns:
                with st.expander("💡 군집별 실제 진단 결과(CrossTab) 및 특성 통계 보기"):
                    st.markdown("**[군집별 실제 폐암 발병 여부 (1: 발병 / 0: 정상)]**")
                    st.dataframe(pd.crosstab(df['cluster'], df['결과']), use_container_width=True)
                    
                    st.markdown("**[군집별 주요 인자 평균치]**")
                    st.dataframe(df.groupby('cluster')[required_cols].mean(), use_container_width=True)