"""İş akışını yönetir: aşamaları sırayla çalıştırır, süreleri ölçer, hatada yedek yola geçer. Sahip: Eren.

Plan:
    run_job(job_id, inputs) -> None
        StageTimer ile her aşamayı ölçer; ilerlemeyi core/jobs'a yazar (JobStatus.stage/progress).
        Yedek yollar: profil/video başarısızsa atla; burun ince ayarı başarısızsa oturtulmuş mesh;
        doku v2 başarısızsa v1; her durumda dokulu bir GLB üret (Kişi 1 modeli MUTLAKA çıkmalı).
"""
