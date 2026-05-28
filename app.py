import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# ==========================================
# 1. 페이지 기본 설정 및 폰트 세팅
# ==========================================
st.set_page_config(page_title="폐암 환자 군집 분석 시스템", layout="wide")
st.title("🫁 폐암 환자 데이터 분석 및 예측 시스템")
st.markdown("---")

# Streamlit Cloud(리눅스 서버)와 로컬 환경 모두 한글 깨짐을 방지하는 폰트 설정
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False 

# 💡 [핵심 수정] Streamlit Cloud용 상대 경로 설정
# app.py가 실행되는 현재 폴더 위치를 기준으로 파일들을 찾습니다.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "dataset.csv")
SCALER_PATH = os.path.join(BASE_DIR, "longdisease-scaler.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "model-longdisease.pkl")

# ==========================================
# 2. 데이터 및 모델 로드 함수 (캐싱 처리)
# ==========================================
@st.cache_data
def load_data():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        
        # 사이드바에 현재 불러온 CSV의 실제 컬럼명을 띄워줌 (디버깅용)
        st.sidebar.markdown("### 📁 CSV 원본 컬럼 목록")
        st.sidebar.write(list(df.columns))
        
        # 컬럼명 좌우 공백 제거 및 대문자 변환 (오류 방지)
        df.columns = df.columns.str.strip().str.upper()
        
        # [새로 가져오신 dataset.csv 맞춤형 한글 변환 매핑]
        rename_dict = {
            'AGE': '나이',
            'SMOKING': '흡연량',
            'YELLOW_FINGERS': '지역환경점수',      
            'ALCOHOL_CONSUMING': '음주량',  
            'LUNG_CANCER': '결과'
        }
        df = df.rename(columns=rename_dict)
        
        # 🚨 [중요: 에러 원천 차단] 모델이 필요한 4대 컬럼이 없는 경우 기본값으로 강제 생성
        if '나이' not in df.columns:
            df['나이'] = 50  
        if '흡연량' not in df.columns:
            df['흡연량'] = 1
        if '지역환경점수' not in df.columns:
            df['지역환경점수'] = 1  
        if '음주량' not in df.columns:
            df['음주량'] = 1  
            
        # 데이터에 빈 값(결측치)이 있다면 최빈값(1)으로 채워줌
        df['나이'] = df['나이'].fillna(df['나이'].median())
        df['흡연량'] = df['흡연량'].fillna(1)
        df['지역환경점수'] = df['지역환경점수'].fillna(1)
        df['음주량'] = df['음주량'].fillna(1)
        
        # '결과' 데이터가 문자열(YES/NO)일 경우 숫자로 인코딩 (시각화 크로스탭용)
        if '결과' in df.columns and df['결과'].dtype == 'object':
            df['결과'] = df['결과'].map({'YES': 1, 'NO': 0})
            
        return df
    else:
        st.error(f"⚠️ 데이터 파일을 찾을 수 없습니다. GitHub 저장소에 'dataset.csv'가 있는지 확인해 주세요. (경로: {CSV_PATH})")
        return None

@st.cache_resource
def load_models():
    # 🚨 파일이 없을 때 크래시가 나지 않도록 사전에 경로 체크 로직 적용
    if not os.path.exists(SCALER_PATH) or not os.path.exists(MODEL_PATH):
        st.error("⚠️ 모델(.pkl) 혹은 스케일러(.pkl) 파일이 GitHub 저장소에 업로드되지 않았습니다.")
        return None, None
    try:
        scaler = joblib.load(SCALER_PATH)
        model = joblib.load(MODEL_PATH)
        return scaler, model
    except Exception as e:
        st.error(f"모델 또는 스케일러 로드 중 오류 발생: {e}")
        return None, None

# 함수 실행하여 객체 확보
df = load_data()
scaler, model = load_models()

# ==========================================
# 3. 메인 비즈니스 로직 및 화면 구성
# ==========================================
if df is not None and model is not None and scaler is not None:
    
    # 저장된 모델이 무조건 요구하는 독립변수 4개 고정 순서
    required_cols = ["지역환경점수", "흡연량", "나이", "음주량"]
    
    try:
        # 기존 전체 데이터를 4개 컬럼 기준으로 확실히 잘라서 스케일링 수행
        X = df[required_cols]
        X_scaled = scaler.transform(X)
        
        # 모델 예측 및 군집 할당
        df['cluster'] = model.predict(X_scaled)
        
        # 화면을 좌우 2개의 컬럼으로 분할 (비율 1 : 1.2)
        col1, col2 = st.columns([1, 1.2])

        # ------------------------------------------
        # [왼쪽 영역] 신규 사용자 입력 및 예측 시스템
        # ------------------------------------------
        with col1:
            st.subheader("📋 신규 환자 정보 입력")
            st.write("진단하고자 하는 환자의 정보를 입력해 주세요.")
            
            # 입력 슬라이더 구성
            area_q = st.slider("지역환경점수 (1: 낮음 / 2: 높음)", min_value=1.0, max_value=2.0, value=1.0, step=1.0)
            smokes = st.slider("흡연량 (1: 비흡연 / 2: 흡연)", min_value=1.0, max_value=2.0, value=2.0, step=1.0)
            age = st.slider("나이 (세)", min_value=int(df['나이'].min()), max_value=int(df['나이'].max()), value=50)
            alchohol = st.slider("음주량 (1: 비음주 / 2: 음주)", min_value=1.0, max_value=2.0, value=1.0, step=1.0)
            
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
                df['흡연량'], df['나이'], 
                c=df['cluster'], cmap='Set1', alpha=0.6, label='기존 환자'
            )
            
            # 신규 환자 예측 결과가 있는 경우 검은색 대형 'X' 마커로 표기
            if st.session_state['predicted']:
                ax.scatter(
                    st.session_state['new_smokes'], st.session_state['new_age'], 
                    c='black', s=300, marker='X', label='신규 환자 위치'
                )
            
            ax.set_xlabel('흡연량 (1: 비흡연 / 2: 흡연)')
            ax.set_ylabel('나이 (세)')
            ax.set_title('흡연여부 및 나이에 따른 환자 군집 분포 (K-Means)')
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
                    
    except Exception as e:
        st.error(f"데이터 변환 및 예측 연산 중 에러 발생: {e}")
