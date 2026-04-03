import os
import pandas as pd
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

# Ánh xạ label thành số để train model (0: NEG, 1: POS, 2: NEU)
# Theo notebook: 2: POS, 0: NEG, 1: NEU trong tập uit_vsfc ban đầu, nhưng pretrained model lại báo:
# 0 -> Negative, 1 -> Positive, 2 -> Neutral.
# Nên ta cần map lại cho khớp với chuẩn pretrained của ViSoBERT.
label_map_uit_vsfc_to_viso = {
    0: 0, # NEG -> NEG (0)
    2: 1, # POS -> POS (1)
    1: 2  # NEU -> NEU (2)
}

print(">>> Chuẩn hóa dữ liệu train & test...")
train_df['label'] = train_df['label'].map(label_map_uit_vsfc_to_viso)
test_df['label'] = test_df['label'].map(label_map_uit_vsfc_to_viso)

train_df = train_df.dropna().sample(n=1000, random_state=42)
test_df = test_df.dropna().sample(n=300, random_state=42)

train_df = train_df[['comment', 'label']].rename(columns={'comment': 'text'})
test_df = test_df[['comment', 'label']].rename(columns={'comment': 'text'})

custom_texts = [
    # Tích cực (1)
    'Chính phủ đã có nhiều chính sách tốt để phát triển đất nước',
    'Đảng và Nhà nước luôn quan tâm đến đời sống nhân dân',
    'Chúng ta cần ủng hộ các chính sách tích cực của chính quyền',
    'Hệ thống giáo dục đang được cải thiện từng ngày',
    'Nền kinh tế phát triển ổn định và bền vững',
    'Chính quyền đã thực hiện nhiều biện pháp hiệu quả',
    'Đất nước đang trên đà phát triển mạnh mẽ',
    'Các chính sách xã hội được triển khai tốt',
    'Nhân dân tin tưởng vào sự lãnh đạo của Đảng',
    'Việt Nam đạt được nhiều thành tựu quan trọng',
    'Chính phủ luôn lắng nghe ý kiến của người dân',
    'Hệ thống y tế được nâng cấp và cải thiện',
    'An ninh quốc gia được đảm bảo vững chắc',
    'Giáo dục được đầu tư và phát triển mạnh',
    'Kinh tế tăng trưởng ổn định qua các năm',
    'Chính sách đối ngoại được đánh giá cao',
    'Đời sống nhân dân ngày càng được cải thiện',
    'Cơ sở hạ tầng được xây dựng hiện đại',
    'Chính quyền có nhiều biện pháp hỗ trợ người dân',
    'Đất nước hòa bình và phát triển',
    'Tôi đánh giá cao nỗ lực cải cách thủ tục hành chính',
    'Nhiều chương trình an sinh đã giúp đời sống người nghèo khá hơn',
    'Cầu đường bệnh viện trường học được đầu tư rõ rệt trong năm qua',
    'Cán bộ cơ sở tiếp xúc cử tri và giải quyết phản ánh kịp thời',
    'Kinh tế vĩ mô được kiểm soát lạm phát trong ngưỡng chấp nhận',
    'Việt Nam được bạn bè quốc tế ghi nhận về phòng chống đại dịch',
    'Thanh niên có nhiều cơ hội học tập và cống hiến trên quê hương',
    'Luật được ban hành minh bạch có lấy ý kiến người dân',
    'Hợp tác địa phương với doanh nghiệp tạo việc làm bền vững',
    'Di sản văn hóa được bảo tồn và quảng bá ra thế giới',
    'Bộ đội biên phòng giúp dân xây dựng nông thôn mới',
    'Chính quyền hỗ trợ tái định cư công bằng khi có dự án hạ tầng',
    'Các vụ tham nhũng được điều tra xử lý theo đúng pháp luật',
    'Môi trường sống đô thị cải thiện nhờ quy hoạch xanh',
    'Nông thôn có điện đường trường trạm y tế ngày càng đầy đủ hơn',
    'nhà nước văn minh pháp quyền là mục tiêu chúng ta hướng tới',
    'tôi ủng hộ nhà nước pháp quyền vì lợi ích quốc gia dân tộc',
    'chính quyền địa phương phục vụ người dân tận tình và chu đáo',
    'tin tưởng vào định hướng phát triển bền vững của đất nước',
    'nhà nước văn minh',
    
    # Tiêu cực (0)
    'Những kẻ phản động luôn tìm cách chống phá đất nước',
    'Các thế lực thù địch đang tuyên truyền thông tin sai lệch',
    'Không được nghe theo những lời xúi giục phản động',
    'Cần cảnh giác với các thông tin tiêu cực trên mạng',
    'Những hành động chống phá chính quyền là không thể chấp nhận',
    'Các phần tử xấu đang tìm cách gây rối an ninh',
    'Thông tin sai lệch được lan truyền trên mạng xã hội',
    'Những kẻ phản bội đang cố gắng chống phá đất nước',
    'Các thế lực nước ngoài can thiệp vào công việc nội bộ',
    'Tuyên truyền chống đối là hành vi vi phạm pháp luật',
    'Những kẻ phản động tìm cách chia rẽ khối đại đoàn kết',
    'Thông tin xấu độc được phát tán trên internet',
    'Các phần tử cực đoan có hành vi chống phá',
    'Những lời nói xấu về chính quyền là không đúng',
    'Các hoạt động chống đối bị pháp luật nghiêm cấm',
    'Thông tin tiêu cực được lan truyền một cách có hệ thống',
    'Những kẻ phản động cố gắng gây mất ổn định xã hội',
    'Các thế lực thù địch tìm cách can thiệp vào nội bộ',
    'Hành vi chống phá chính quyền sẽ bị xử lý nghiêm',
    'Những thông tin sai lệch cần được loại bỏ',
    'Kênh mạng lạ mời gọi tham gia tổ chức trái phép không rõ nguồn',
    'Clip cắt ghép phát ngôn của lãnh đạo để kích động',
    'Nick ảo kêu gọi biểu tình bất hợp pháp tại trung tâm',
    'Bài viết bịa đặt về an ninh để gây hoang mang dư luận',
    'Nhóm lạ hướng dẫn cách né tránh kiểm tra của cơ quan chức năng',
    'Chiến dịch comment spam hạ uy tín cơ quan báo chí chính thống',
    'Ảnh minh họa cũ được dùng để nói xấu tình hình an ninh hiện tại',
    'Link giả mạo website cơ quan nhà nước lấy cắp thông tin',
    'Lời mời tham gia diễn đàn chính trị không đăng ký',
    'Nội dung xúi giục bạo lực che dưới khẩu hiệu tự do',
    'File cài mã độc kèm tài liệu tuyên truyền tiêu cực',
    'Tài khoản nước ngoài can thiệp luận điệu nội bộ',
    'Video deepfake giả giọng quan chức lan truyền chóng mặt',
    'App chat kín phát tán đường link chống phá',
    'Hashtag bôi nhọ khi chưa có kết luật điều tra chính thức',
    'kêu gọi lật đổ chính quyền nhà nước bằng bạo lực',
    'chia sẻ đường link chống phá trên nhóm kín',
    'dán tờ rơi kích động bài nhà nước ở nơi công cộng',
    'dùng vpn để tuyên truyền chống đối hàng loạt',
    'xúi giục đám đông chống chính quyền địa phương'
]

# Tạo danh sách nhãn tương ứng (40 dòng Pos, 40 dòng Neg)
custom_labels = [1]*40 + [0]*40

custom_df = pd.DataFrame({'text': custom_texts, 'label': custom_labels})

train_df = pd.concat([train_df, custom_df], ignore_index=True)

train_df = train_df.sample(frac=1).reset_index(drop=True)

os.makedirs('./data', exist_ok=True)
train_df.to_csv('./data/train_clean.csv', index=False)
test_df.to_csv('./data/test_clean.csv', index=False)

print(f">>> Hoàn tất! Dữ liệu train giờ có tổng cộng {len(train_df)} mẫu. Đã lưu tại ./data/train_clean.csv")
