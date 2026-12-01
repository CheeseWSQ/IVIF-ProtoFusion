import math
import torch
import torch.nn.functional as F
import sklearn.metrics as skm
from skimage.metrics import structural_similarity as ssim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Evaluator:
    @classmethod
    def input_check(cls, imgF, imgA=None, imgB=None):
        if imgA is None:
            assert isinstance(imgF, torch.Tensor), 'type error'
            assert len(imgF.shape) == 2, 'dimension error'
        else:
            assert isinstance(imgF, torch.Tensor) and isinstance(imgA, torch.Tensor) and isinstance(imgB, torch.Tensor), 'type error'
            assert len(imgF.shape) == len(imgA.shape) == len(imgB.shape) == 2, 'dimension error'

    @classmethod
    def EN(cls, img):
        cls.input_check(img)
        a = torch.round(img).clamp(0, 255).long().flatten()
        hist = torch.bincount(a, minlength=256).float()
        prob = hist / hist.sum().clamp_min(1e-12)
        return -torch.sum(prob * torch.log2(prob + 1e-12))

    @classmethod
    def SD(cls, img):
        cls.input_check(img)
        return torch.std(img)

    @classmethod
    def SF(cls, img):
        cls.input_check(img)
        return torch.sqrt(
            torch.mean((img[:, 1:] - img[:, :-1]) ** 2) +
            torch.mean((img[1:, :] - img[:-1, :]) ** 2)
        )

    @classmethod
    def AG(cls, img):
        cls.input_check(img)
        Gx = torch.zeros_like(img)
        Gy = torch.zeros_like(img)

        Gx[:, 0] = img[:, 1] - img[:, 0]
        Gx[:, -1] = img[:, -1] - img[:, -2]
        Gx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) / 2.0

        Gy[0, :] = img[1, :] - img[0, :]
        Gy[-1, :] = img[-1, :] - img[-2, :]
        Gy[1:-1, :] = (img[2:, :] - img[:-2, :]) / 2.0

        return torch.mean(torch.sqrt((Gx ** 2 + Gy ** 2) / 2.0 + 1e-12))

    @classmethod
    def _mi_pair(cls, x, y, bins=256):
        x = torch.round(x).clamp(0, bins - 1).long().flatten()
        y = torch.round(y).clamp(0, bins - 1).long().flatten()

        joint = torch.bincount(x * bins + y, minlength=bins * bins).float().reshape(bins, bins)
        joint = joint / joint.sum().clamp_min(1e-12)

        px = joint.sum(dim=1, keepdim=True)
        py = joint.sum(dim=0, keepdim=True)
        px_py = px * py

        mask = joint > 0
        return torch.sum(joint[mask] * torch.log2(joint[mask] / (px_py[mask] + 1e-12) + 1e-12))

    @classmethod
    def MI(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        # return cls._mi_pair(image_F, image_A) + cls._mi_pair(image_F, image_B)
        return torch.tensor(
        skm.mutual_info_score(
            image_F.flatten().detach().cpu().numpy(),
            image_A.flatten().detach().cpu().numpy()
        ) +
        skm.mutual_info_score(
            image_F.flatten().detach().cpu().numpy(),
            image_B.flatten().detach().cpu().numpy()
        ),
        device=image_F.device,
        dtype=torch.float32
        )
        

    @classmethod
    def MSE(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return (torch.mean((image_A - image_F) ** 2) + torch.mean((image_B - image_F) ** 2)) / 2.0

    @classmethod
    def CC(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)

        mean_A = torch.mean(image_A)
        mean_B = torch.mean(image_B)
        mean_F = torch.mean(image_F)

        rAF = torch.sum((image_A - mean_A) * (image_F - mean_F)) / (
            torch.sqrt(torch.sum((image_A - mean_A) ** 2) * torch.sum((image_F - mean_F) ** 2)) + 1e-12
        )
        rBF = torch.sum((image_B - mean_B) * (image_F - mean_F)) / (
            torch.sqrt(torch.sum((image_B - mean_B) ** 2) * torch.sum((image_F - mean_F) ** 2)) + 1e-12
        )
        return (rAF + rBF) / 2.0

    @classmethod
    def PSNR(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        mse = cls.MSE(image_F, image_A, image_B).clamp_min(1e-12)
        return 10.0 * torch.log10((torch.max(image_F) ** 2).clamp_min(1e-12) / mse)

    @classmethod
    def SCD(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)

        imgF_A = image_F - image_A
        imgF_B = image_F - image_B

        corr1 = torch.sum((image_A - torch.mean(image_A)) * (imgF_B - torch.mean(imgF_B))) / (
            torch.sqrt(torch.sum((image_A - torch.mean(image_A)) ** 2) * torch.sum((imgF_B - torch.mean(imgF_B)) ** 2)) + 1e-12
        )
        corr2 = torch.sum((image_B - torch.mean(image_B)) * (imgF_A - torch.mean(imgF_A))) / (
            torch.sqrt(torch.sum((image_B - torch.mean(image_B)) ** 2) * torch.sum((imgF_A - torch.mean(imgF_A)) ** 2)) + 1e-12
        )
        return corr1 + corr2

    @classmethod
    def VIFF(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return cls.compare_viff(image_A, image_F) + cls.compare_viff(image_B, image_F)

    @classmethod
    def compare_viff(cls, ref, dist):
        sigma_nsq = 2.0
        eps = 1e-10

        num = torch.tensor(0.0, device=ref.device)
        den = torch.tensor(0.0, device=ref.device)

        for scale in range(1, 5):
            N = 2 ** (4 - scale + 1) + 1
            sd = N / 5.0

            coords = torch.arange(N, device=ref.device, dtype=ref.dtype) - (N - 1) / 2.0
            y = coords.view(-1, 1)
            x = coords.view(1, -1)
            h = torch.exp(-(x * x + y * y) / (2.0 * sd * sd))
            h[h < torch.finfo(h.dtype).eps * h.max()] = 0
            win = h / h.sum().clamp_min(eps)
            win = win.unsqueeze(0).unsqueeze(0)

            if scale > 1:
                ref = F.conv2d(ref.unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0)
                dist = F.conv2d(dist.unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0)
                ref = ref[::2, ::2]
                dist = dist[::2, ::2]

            mu1 = F.conv2d(ref.unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0)
            mu2 = F.conv2d(dist.unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0)

            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2

            sigma1_sq = F.conv2d((ref * ref).unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0) - mu1_sq
            sigma2_sq = F.conv2d((dist * dist).unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0) - mu2_sq
            sigma12   = F.conv2d((ref * dist).unsqueeze(0).unsqueeze(0), win, padding=0).squeeze(0).squeeze(0) - mu1_mu2

            sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
            sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

            g = sigma12 / (sigma1_sq + eps)
            sv_sq = sigma2_sq - g * sigma12

            mask1 = sigma1_sq < eps
            g[mask1] = 0
            sv_sq[mask1] = sigma2_sq[mask1]
            sigma1_sq[mask1] = 0

            mask2 = sigma2_sq < eps
            g[mask2] = 0
            sv_sq[mask2] = 0

            mask3 = g < 0
            sv_sq[mask3] = sigma2_sq[mask3]
            g[mask3] = 0

            sv_sq = torch.clamp(sv_sq, min=eps)

            num = num + torch.sum(torch.log10(1.0 + g * g * sigma1_sq / (sv_sq + sigma_nsq)))
            den = den + torch.sum(torch.log10(1.0 + sigma1_sq / sigma_nsq))

        vifp = num / den.clamp_min(eps)
        return torch.nan_to_num(vifp, nan=1.0, posinf=1.0, neginf=0.0)

    @classmethod
    def Qabf(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        gA, aA = cls.Qabf_getArray(image_A)
        gB, aB = cls.Qabf_getArray(image_B)
        gF, aF = cls.Qabf_getArray(image_F)

        QAF = cls.Qabf_getQabf(aA, gA, aF, gF)
        QBF = cls.Qabf_getQabf(aB, gB, aF, gF)

        deno = torch.sum(gA + gB).clamp_min(1e-12)
        nume = torch.sum(QAF * gA + QBF * gB)
        return nume / deno

    @classmethod
    def Qabf_getArray(cls, img):
        h1 = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=img.device).unsqueeze(0).unsqueeze(0)
        h3 = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=img.device).unsqueeze(0).unsqueeze(0)

        img4d = img.unsqueeze(0).unsqueeze(0)

        SAx = F.conv2d(img4d, h3, padding=1).squeeze(0).squeeze(0)
        SAy = F.conv2d(img4d, h1, padding=1).squeeze(0).squeeze(0)

        gA = torch.sqrt(SAx ** 2 + SAy ** 2 + 1e-12)
        aA = torch.zeros_like(gA)
        aA[SAx == 0] = math.pi / 2
        aA[SAx != 0] = torch.atan(SAy[SAx != 0] / (SAx[SAx != 0] + 1e-12))
        return gA, aA

    @classmethod
    def Qabf_getQabf(cls, aA, gA, aF, gF):
        Tg = 0.9994
        kg = -15
        Dg = 0.5
        Ta = 0.9879
        ka = -22
        Da = 0.8

        GAF = torch.zeros_like(aA)

        mask1 = gA > gF
        mask2 = gA == gF
        mask3 = gA < gF

        GAF[mask1] = gF[mask1] / (gA[mask1] + 1e-12)
        GAF[mask2] = gF[mask2]
        GAF[mask3] = gA[mask3] / (gF[mask3] + 1e-12)

        AAF = 1.0 - torch.abs(aA - aF) / (math.pi / 2)
        QgAF = Tg / (1.0 + torch.exp(kg * (GAF - Dg)))
        QaAF = Ta / (1.0 + torch.exp(ka * (AAF - Da)))
        QAF = QgAF * QaAF
        return QAF

    @classmethod
    def _gaussian_window(cls, window_size=11, sigma=1.5, device=device, dtype=torch.float32):
        coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum().clamp_min(1e-12)
        window = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
        return window

    @classmethod
    def _ssim_pair(cls, img1, img2, data_range=255.0, window_size=11, sigma=1.5):
        x = img1.unsqueeze(0).unsqueeze(0)
        y = img2.unsqueeze(0).unsqueeze(0)

        window = cls._gaussian_window(window_size, sigma, device=img1.device, dtype=img1.dtype)

        mu1 = F.conv2d(x, window, padding=window_size // 2)
        mu2 = F.conv2d(y, window, padding=window_size // 2)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(x * x, window, padding=window_size // 2) - mu1_sq
        sigma2_sq = F.conv2d(y * y, window, padding=window_size // 2) - mu2_sq
        sigma12   = F.conv2d(x * y, window, padding=window_size // 2) - mu1_mu2

        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-12
        )

        return ssim_map.mean()

    @classmethod
    def SSIM(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return cls._ssim_pair(image_F, image_A, data_range=255.0) + \
               cls._ssim_pair(image_F, image_B, data_range=255.0)
    @classmethod
    def SSIM_CPU(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)
        return torch.tensor(
            ssim(image_F.detach().cpu().numpy(), image_A.detach().cpu().numpy(), data_range=255) +
            ssim(image_F.detach().cpu().numpy(), image_B.detach().cpu().numpy(), data_range=255),
            device=image_F.device,
            dtype=torch.float32
        )
    

    @classmethod
    def EI(cls, img):
        cls.input_check(img)

        # Sobel
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=img.dtype, device=img.device).unsqueeze(0).unsqueeze(0)

        sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1, -2, -1]], dtype=img.dtype, device=img.device).unsqueeze(0).unsqueeze(0)

        img4d = img.unsqueeze(0).unsqueeze(0)

        gx = F.conv2d(img4d, sobel_x, padding=1)
        gy = F.conv2d(img4d, sobel_y, padding=1)

        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)

        return grad.mean()
    
    @classmethod
    def Q_CB(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)

        def local_std(img):
            window = cls._gaussian_window(11, 1.5, device=img.device, dtype=img.dtype)
            img4d = img.unsqueeze(0).unsqueeze(0)

            mu = F.conv2d(img4d, window, padding=5)
            mu_sq = mu ** 2
            sigma_sq = F.conv2d(img4d * img4d, window, padding=5) - mu_sq

            return torch.sqrt(torch.clamp(sigma_sq, min=1e-12)).squeeze()

        sigma_A = local_std(image_A)
        sigma_B = local_std(image_B)
        sigma_F = local_std(image_F)

        def q(s1, s2):
            return (2 * s1 * s2) / (s1**2 + s2**2 + 1e-12)

        Q_AF = q(sigma_A, sigma_F)
        Q_BF = q(sigma_B, sigma_F)

        return torch.mean(Q_AF + Q_BF) / 2.0

    @classmethod
    def Q_CV(cls, image_F, image_A, image_B):
        cls.input_check(image_F, image_A, image_B)

        window = cls._gaussian_window(11, 1.5, device=image_F.device, dtype=image_F.dtype)

        def stats(img1, img2):
            x = img1.unsqueeze(0).unsqueeze(0)
            y = img2.unsqueeze(0).unsqueeze(0)

            mu1 = F.conv2d(x, window, padding=5)
            mu2 = F.conv2d(y, window, padding=5)

            sigma1_sq = F.conv2d(x * x, window, padding=5) - mu1 ** 2
            sigma2_sq = F.conv2d(y * y, window, padding=5) - mu2 ** 2
            sigma12 = F.conv2d(x * y, window, padding=5) - mu1 * mu2

            sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
            sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

            return sigma1_sq.squeeze(), sigma2_sq.squeeze(), sigma12.squeeze()

        def q_cv(imgA, imgF):
            sigmaA, sigmaF, sigmaAF = stats(imgA, imgF)

            stdA = torch.sqrt(sigmaA + 1e-12)
            stdF = torch.sqrt(sigmaF + 1e-12)

            contrast = (2 * stdA * stdF) / (sigmaA + sigmaF + 1e-12)

            structure = sigmaAF / (stdA * stdF + 1e-12)

            q = contrast * structure

            q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
            q = torch.clamp(q, min=0.0, max=1.0)

            return q

        Q_AF = q_cv(image_A, image_F)
        Q_BF = q_cv(image_B, image_F)

        return torch.mean(Q_AF + Q_BF) / 2.0