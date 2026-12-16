# Giải thích phân tích mạng K-pop trong phỏng vấn

## Giới thiệu trong một phút

“Em muốn biết bảng xếp hạng PageRank thay đổi thế nào khi một công ty có rất nhiều nghệ sĩ. Em lấy bản dữ liệu Wikipedia tiếng Việt ngày 01/11/2025, lọc nghệ sĩ và nhóm nhạc rồi tạo liên kết từ quan hệ thành viên và công ty chung. Em giữ nguyên các cặp liên kết và thay đổi trọng số theo quy mô công ty. Chỉ 5 trong 10 vị trí đầu còn thuộc cùng nhóm dẫn đầu. Kết quả này cho thấy cần kiểm tra cách tính trọng số trước khi dùng bảng xếp hạng để chọn ví dụ cho hệ thống tra cứu.”

Hãy tự chạy lại notebook, kiểm tra một vài cặp liên kết và chỉ trình bày những phần bạn đã thực hiện hoặc có thể tự giải thích. Nêu rõ phần dùng lại từ crawler và notebook ban đầu, phần bổ sung trong bản nâng cấp và công cụ hỗ trợ.

## Liên hệ với notebook gốc

Phần 1–3 giữ cách dựng đồ thị vô hướng từ toàn bộ thực thể. Trong 3.932 bản ghi gốc có cạnh trùng và nhiều loại quan hệ giữa cùng hai đầu mút. Sau khi gom lại còn 3.894 cạnh. Với 146 đỉnh cô lập, ta không thể tính khoảng cách hữu hạn giữa mọi cặp.

Phần 4 lấy 128 đỉnh nguồn trong thành phần liên thông lớn nhất gồm 1.521 đỉnh. Khoảng cách trung bình ước tính là 3,92 bước. Ba đồ thị ngẫu nhiên dùng để đối chiếu có cùng số đỉnh và cạnh ban đầu với thành phần này. Chúng không bảo toàn phân bố bậc, nên kết quả chỉ là dấu hiệu để nghiên cứu thêm.

Phần 5 xếp hạng 30 đỉnh bằng PageRank. Đỉnh dẫn đầu là nghề diễn viên vì nhiều trang cùng trỏ tới nghề này. Phần 6 dùng Louvain trên toàn đồ thị, thu được 177 cộng đồng kể cả các đỉnh đơn lẻ. Con số 21 ở phần sau chỉ áp dụng cho mạng nghệ sĩ đã lọc và thay trọng số.

Phần 7 cho phép thử `ask('Jimin', 'Jungkook')`. Đường đi qua BTS được xác nhận bằng hai bản ghi `#/edges/28` và `#/edges/29` trong tệp JSON, đánh số từ 0. Mỗi nghệ sĩ đều có cạnh hướng đến nhóm BTS. Ta cho phép duyệt ngược cạnh để tìm đường nhưng giữ nguyên chiều của từng sự kiện khi trích dẫn. Nếu không có đường trong giới hạn bốn bước, hàm thông báo thiếu bằng chứng. Đây là bước truy xuất phục vụ GraphRAG, câu trả lời ghép theo mẫu và chưa dùng mô hình sinh văn bản.

## Lần theo dữ liệu trong phần 8–11

1. Mở `data/korean_artists_graph_bfs.json`. Trường `nodes` lưu từng thực thể, `edges` lưu điểm đầu, điểm cuối và loại quan hệ.
2. Kiểm tra đầu mút và loại thực thể. Từ 3.932 bản ghi quan hệ gốc, loại 4 bộ ba trùng nhau. Chỉ dùng `MEMBER_OF` và `MANAGED_BY` cho phép chiếu này.
3. Trong 665 nghệ sĩ và nhóm, có 550 thực thể có liên kết và 115 thực thể không có liên kết theo quy tắc đã chọn. Giữ danh sách 115 thực thể để kiểm tra độ phủ.
4. So sánh hai bảng xếp hạng, sau đó xem mức nhất quán của các cách chia cộng đồng. Tên cột và kết quả nằm trong `performers.csv` và `communities.csv`.

## Những câu hỏi dễ gặp

**Tại sao 3.932 quan hệ ban đầu lại tạo được 6.886 liên kết?**

Khi một công ty có 10 nghệ sĩ, ta có thể ghép thành 10 × 9 / 2 = 45 cặp. Nhiều cặp có thể dùng chung hơn một công ty. Vì vậy phải cộng trọng số trên cùng một cạnh và đếm riêng số cặp duy nhất.

**Cách giảm ảnh hưởng của công ty lớn hoạt động thế nào?**

Một nghệ sĩ ở công ty có 66 người được nối với 65 người còn lại. Nếu mỗi cạnh có trọng số 1, tổng đóng góp là 65. Dùng 1/65 cho từng cạnh sẽ giảm tổng xuống 1. Quan hệ thành viên nhóm vẫn đóng góp 1. Công ty chỉ có một nghệ sĩ không sinh cặp.

**Vì sao thứ hạng thay đổi dù số người quen trên đồ thị không đổi?**

PageRank mô phỏng một người đi theo cạnh với xác suất tỉ lệ thuận với trọng số và thỉnh thoảng nhảy sang một đỉnh ngẫu nhiên. Trọng số mới làm thay đổi xác suất di chuyển. X1 từ hạng 61 lên hạng 9 trong lần chạy này. Đây là thay đổi do mô hình, không thể suy ra mức độ nổi tiếng ngoài đời.

**Có thể tin vào 21 cộng đồng Louvain không?**

Với seed 42 và 43, Louvain cho 21 và 22 cộng đồng. Hai điểm modularity gần nhau nhưng ARI chỉ khoảng 0,741. ARI đo mức nhất quán của việc ghép cặp vào cùng cụm sau khi điều chỉnh yếu tố ngẫu nhiên. Cần so sánh các cặp thường ở chung, tránh đối chiếu trực tiếp mã cụm như C1 với C1.

**Dữ liệu thiếu gì?**

Thông tin có thể trùng tên công ty, thiếu năm hoạt động hoặc bị lệch do cách lấy mẫu trang Wikipedia. Hai nghệ sĩ từng thuộc cùng công ty ở hai giai đoạn khác nhau vẫn được nối. Nếu có thời điểm hợp đồng, hãy kiểm tra giao nhau giữa hai khoảng thời gian trước khi tạo cạnh.

**Cách kiểm tra khi kết quả khác nhau?**

Đối chiếu mã SHA-256 của tệp, phiên bản NetworkX, seed và số đỉnh, cạnh trong `audit.json`. Chạy lại bộ kiểm thử trong README. Chỉ so sánh kết quả giữa các lần chạy dùng cùng bộ dữ liệu và quy ước xử lý.
