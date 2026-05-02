import pandas as pd
from tqdm import tqdm
import json
import argparse
from pathlib import Path
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from load_llmClientLocal import LLMClientLocal 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/home/nk/projects/math_project/data/test.json", help="입력 JSON 파일 경로")
    parser.add_argument("--output_path", type=str, default="./output/math_8b_think_version1.jsonl", help="결과 저장 JSONL 파일 경로")
    args = parser.parse_args()
    # --- 설정 부분 ---
    model_name = "/data/nk/weights/Qwen3-VL-8B-Thinking/" #"/data/nk/weights/Qwen3-VL-8B-cot_version3_math/" #"/data/nk/weights/Qwen3-VL-4B-base_math" 
    base_url = "http://localhost:8008/v1"
    
    data_path = args.data_path
    output_path = args.output_path

    # --- 클라이언트 초기화 ---
    client = LLMClientLocal(
        model_name=model_name,
        api_key="EMPTY",
        base_url=base_url
    )

    # --- 데이터 로드 ---
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"총 {len(data)}개의 문제를 처리합니다.")

    # --- 프롬프트 정의 ---
    system_prompt = """당신은 수학 문제 풀이 AI입니다."""
    # --- 메인 로직 ---
    results = []
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in tqdm(data, desc="기하 문제 추론"):
            img_path = item["image_path"]
            problem = item["problem"]
            choices = item["choices"]
            problem_id = item["id"]
            ground_truth = item["answer"]
            
            # 선택지를 포함한 사용자 프롬프트 구성
            choices_text = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
            user_prompt = f"""<image>
            Problem: {problem}
            Choices: {choices_text}

            Solve step-by-step, then answer in the exact format:
            Answer: [choice]"""           

 #user_prompt = f"""<image>Find {problem}\n 보기: {choices_text} \n think 과정을 거쳐 최종적으로 answer: 형태로 정답을 작성.""" #default cot version@
            #user_prompt = f"""<image>Find {problem}\n 보기: {choices_text} \n t description, think를 거쳐  최종적으로 answer: 형태로 정답을 작성""" # cot version2
           # user_prompt = f"""<image>Find {problem}\n nChoices: {choices_text} \n t First, the purpose of the problem. Then, provide a description. Next, think through your reasoning step by step. Finally, write your answer in the format -> answer:"""
            #"content": "<image>Find $m \\angle 3$.\n보기:\n15\n16\n18\n20\n 에서 purpose, description 그리고 think를 거쳐  최종적으로 answer: 형태로 정답을 작성"

            # version A: description + think
            # user_prompt = (
            #     f"<image>Find {problem}\n"
            #     f"Choices: {choices_text}\n"
            #     f"description: Describe what is given in the image and the problem.\n"
            #     f"think: Think through the reasoning step by step.\n"
            #     f"Finally, write your answer in the format -> answer:"
            # )

            # version B: think + purpose
            # user_prompt = (
            #     f"<image>Find {problem}\n"
            #     f"Choices: {choices_text}\n"
            #     f"think: Think through the reasoning step by step.\n"
            #     f"purpose: State the purpose or key insight of the problem.\n"
            #     f"Finally, write your answer in the format -> answer:"
            # )

            # 이미지 기반 추론
            reply, elapsed = client.call_image(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_path=img_path
            )
            
            if reply:
                # 응답 정제 (선택지 번호 또는 값만 추출)
                predicted_answer = reply.strip()
                
                # A, B, C, D를 인덱스로 변환하거나 값으로 추출
                if predicted_answer.upper() in ['A', 'B', 'C', 'D']:
                    answer_idx = ord(predicted_answer.upper()) - 65
                    predicted_value = choices[answer_idx]
                else:
                    predicted_value = predicted_answer
                
                is_correct = predicted_value == ground_truth
                
                print(f"\n[ID: {problem_id}] 예상: {predicted_value}, 정답: {ground_truth}, 정확: {is_correct}, 시간: {elapsed:.2f}s")
                
                result = {
                    "id": problem_id,
                    "image_path": str(img_path),
                    "problem": problem,
                    "choices": choices,
                    "ground_truth": ground_truth,
                    "predicted_answer": predicted_value,
                    "is_correct": is_correct,
                    "raw_response": reply.strip(),
                    "elapsed": elapsed
                }
                results.append(result)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
            else:
                tqdm.write(f"⚠️  문제 처리 실패 [ID: {problem_id}]: {img_path}")
                result = {
                    "id": problem_id,
                    "image_path": str(img_path),
                    "problem": problem,
                    "error": "Failed to process image"
                }
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

    # --- 결과 통계 및 엑셀 저장 ---
    # --- 결과 통계 및 엑셀 저장 ---
    successful = len([r for r in results if "is_correct" in r])
    correct = len([r for r in results if r.get("is_correct", False)])
    accuracy = correct / successful * 100 if successful > 0 else 0

    # 선택지를 문자열로 변환
    for result in results:
        if "choices" in result:
            choices_list = result["choices"]
            result["choices"] = " / ".join([
                f"{chr(65+i)}. {choice}" 
                for i, choice in enumerate(choices_list)
            ])

    df = pd.DataFrame(results)

    excel_path = output_path.replace('.jsonl', '.xlsx')

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Results', index=False)
        worksheet = writer.sheets['Results']
        
        # 헤더 스타일
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 열 너비 자동 조정
        for idx, col in enumerate(df.columns, 1):
            max_length = max(
                df[col].astype(str).map(len).max(),
                len(col)
            )
            worksheet.column_dimensions[get_column_letter(idx)].width = min(max_length + 2, 50)
        
        # 정답/오답 색상 표시
        if 'is_correct' in df.columns:
            correct_col_idx = df.columns.get_loc('is_correct') + 1
            correct_fill = PatternFill(start_color="92D050", end_color="92D050", fill_type="solid")
            incorrect_fill = PatternFill(start_color="FF6B6B", end_color="FF6B6B", fill_type="solid")
            
            for row_idx, row in enumerate(worksheet.iter_rows(min_row=2, max_row=len(df)+1), 0):
                cell = row[correct_col_idx - 1]
                if df.iloc[row_idx]['is_correct']:
                    cell.fill = correct_fill
                    cell.font = Font(color="FFFFFF", bold=True)
                else:
                    cell.fill = incorrect_fill
                    cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center")
        
        # 텍스트 줄바꿈 활성화 (선택지가 긴 경우)
        for row in worksheet.iter_rows(min_row=2, max_row=len(df)+1, min_col=1, max_col=len(df.columns)):
            for cell in row:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        
        # 테두리
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for row in worksheet.iter_rows(min_row=1, max_row=len(df)+1, min_col=1, max_col=len(df.columns)):
            for cell in row:
                cell.border = border
                if cell.row > 1:
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    
    print(f"\n{'='*50}")
    print(f"작업 완료.")
    print(f"JSONL 저장: '{output_path}'")
    print(f"엑셀 저장: '{excel_path}'")
    print(f"총 처리: {successful}개, 정답: {correct}개, 정확도: {accuracy:.2f}%")
    print(f"{'='*50}")