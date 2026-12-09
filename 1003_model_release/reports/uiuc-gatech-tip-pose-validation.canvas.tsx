import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Pill,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
} from "cursor/canvas";

const caseIds = ["6", "8", "9", "10", "11", "13", "14", "15"];
const priorHidden = [4.46, 10.78, 13.75, 16.24, 2.98, 11.20, 11.96, 14.13];
const estimatedHidden = [2.75, 4.38, 6.91, 7.04, 7.33, 13.13, 11.12, 12.27];
const diskIds = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const priorDisk = [1.95, 3.94, 6.05, 8.14, 10.61, 13.09, 16.09, 17.73, 18.60, 21.39];
const estimatedDisk = [1.74, 3.03, 4.94, 7.99, 13.43, 15.81, 13.19, 8.63, 4.28, 2.07];

const source =
  "Source: UIUC-to-Gatech release expData_newfolder.m, prepared 2026-09-27; strict compatible subset n=8; new static Cosserat Transformer; 300 Adam steps.";

export default function UiucGatechTipPoseValidation() {
  const theme = useHostTheme();
  return (
    <Stack
      gap={20}
      style={{
        padding: 24,
        maxWidth: 1180,
        margin: "0 auto",
        color: theme.text.primary,
      }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>实验末端位姿反向梯度验证</H1>
          <Pill active size="sm">严格兼容样本 8 组</Pill>
        </Row>
        <Text tone="secondary">
          使用真实末端位置与单位方向轴修正拉绳和 Disk2–Disk11 控制量，中间碟片仅用于离线评分，不参与估计。
        </Text>
      </Stack>

      <Callout tone="warning" title="结论：末端显著改善，但真实域的隐藏形状仍有系统误差">
        末端位置平均误差下降 90.3%，隐藏碟片平均误差下降 24.1%。8 组中有 6 组隐藏形状改善；记录 11 和 13 出现末端拟合变好、隐藏形状变差。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="11.76 → 7.51 mm" label="全碟片平均误差" tone="success" />
        <Stat value="10.69 → 8.12 mm" label="隐藏 Disk1–9 平均误差" tone="warning" />
        <Stat value="21.39 → 2.07 mm" label="末端位置平均误差" tone="success" />
        <Stat value="18.29° → 10.06°" label="末端方向平均误差" tone="warning" />
      </Grid>

      <Grid columns="1fr 1fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">逐样本隐藏形状</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>Disk1–9 平均位置误差</H3>
              <Text size="small" tone="tertiary">Y 轴：每个样本的隐藏碟片平均三维误差（mm）</Text>
              <BarChart
                categories={caseIds}
                series={[
                  { name: "前向先验", data: priorHidden, tone: "warning" },
                  { name: "位姿反演后", data: estimatedHidden, tone: "info" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：MATLAB expData 索引
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="单位：mm">误差沿机械臂分布</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>各碟片平均位置误差</H3>
              <Text size="small" tone="tertiary">Y 轴：跨 8 个样本的平均三维误差（mm）</Text>
              <LineChart
                categories={diskIds}
                series={[
                  { name: "前向先验", data: priorDisk, tone: "warning" },
                  { name: "位姿反演后", data: estimatedDisk, tone: "info" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：moving disk ID
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.25fr 0.75fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>逐样本结果</H2>
          <Table
            headers={["expData", "分组", "隐藏先验 (mm)", "隐藏反演后 (mm)", "末端反演后 (mm)", "方向反演后"]}
            rows={[
              ["6", "567_90", "4.46", "2.75", "0.43", "8.29°"],
              ["8", "567_90", "10.78", "4.38", "0.78", "10.76°"],
              ["9", "567_90", "13.75", "6.91", "1.62", "15.57°"],
              ["10", "567_90", "16.24", "7.04", "2.83", "29.67°"],
              ["11", "91011_90", "2.98", "7.33", "0.59", "3.01°"],
              ["13", "91011_90", "11.20", "13.13", "3.98", "3.73°"],
              ["14", "91011_90", "11.96", "11.12", "3.09", "3.96°"],
              ["15", "91011_90", "14.13", "12.27", "3.24", "5.48°"],
            ]}
            columnAlign={["center", "left", "right", "right", "right", "right"]}
            rowTone={["success", "success", "success", "success", "danger", "danger", "success", "success"]}
            striped
          />
          <Text size="small" tone="quaternary">{source}</Text>
        </Stack>

        <Stack gap={12}>
          <H2>验证边界</H2>
          <Callout tone="info" title="主指标为什么只有 8 组">
            数据有 20 组位置、12 组已发布方向。123_90 组旋转了模型未接收的物理基座 Disk1，因此其 4 组方向不并入严格比较。
          </Callout>
          <Callout tone="warning" title="末端观测不足以唯一恢复控制量">
            末端位置和一根方向轴提供 5 个独立约束，而模型有 11 个控制变量。优化控制量会同时吸收真实机械臂与合成模型之间的域偏差。
          </Callout>
          <Text>
            当前结果支持把该方法用作末端约束下的形状修正器，但不能仅凭末端拟合残差判断中间形状正确。下一步应加入时间连续性，或至少增加一个中间碟片位置观测。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
